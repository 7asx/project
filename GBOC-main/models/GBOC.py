"""GBOC 编码器对比版（基于 notshine/GBOC，原项目授权见文件末尾）。

使用方法
1. 备份原来的 models/GBOC.py，再把本文件放到原位置。保留本地的数据读取和标签处理。
2. 默认 ENCODER = "transformer"。改为 "lstm" 可切回原编码器。切换后重新训练。
3. 从项目根目录按原方法运行 main.py。--AD_Name 只命名输出，不能切换编码器。
4. 两组保持数据划分、窗口、隐藏维度、层数和训练预算一致。此文件保留原有
   离线打分流程，因果掩码只作用于窗口内，不能消除离线构球和阈值带来的未来信息。

修改内容：新增带位置编码、因果掩码的 Transformer；使用原有的每层末时刻拼接；
构球关闭梯度；两个损失复用同一次编码结果；末点目标张量与重构输出形状对齐。
原始项目 https://github.com/notshine/GBOC
"""
from __future__ import division
from __future__ import print_function

import numpy as np
import math
import torch
import torch.nn.functional as F
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler
import tqdm

from models.base import BaseDetector
from utils.dataset import ReconstructDataset, GB_ReconstructDataset
from utils.torch_utility import EarlyStoppingTorch, get_gpu

from granularball_computing.granularball_generation import *
from lib_instance_discrimination import *
import copy

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===== 编码器配置：只改下面这个字符串即可切换，改完后重新启动训练 =====
ENCODER = "lstm"   # "transformer" 或 "lstm"
N_HEADS = 4               # 仅用于 Transformer，hidden_dim 必须是其整数倍


class GBOC_AD_Model(nn.Module):
    """输入 [T, B, F]，返回 [B, 层数*隐藏维度] 的特征和 [B, F] 的末点重构。

    T 是窗口长度，B 是当前批次的窗口数，F 是原始特征数（不含标签）。
    默认使用 Transformer。LSTM 对照组的参数名与计算顺序均与原版一致。
    """

    def __init__(self, batch_size, feats, win_size, hidden_dim, num_layers):
        super().__init__()
        self.name = "GBOC"
        self.batch = batch_size
        self.n_feats = feats
        self.n_window = win_size
        self.n = self.n_feats * self.n_window
        self.encoder_type = ENCODER.lower()
        if min(feats, win_size, hidden_dim, num_layers) < 1:
            raise ValueError("feats, win_size, hidden_dim and num_layers must all be positive")

        if self.encoder_type == "transformer":
            if N_HEADS < 1 or hidden_dim % N_HEADS:
                raise ValueError(
                    f"hidden_dim={hidden_dim} must be divisible by N_HEADS={N_HEADS}"
                )

            # 1. 每个采样时刻是一个 token。将这一时刻的 F 列特征映射为 H 维。
            self.input_proj = nn.Linear(feats, hidden_dim)

            # 2. 固定正弦位置编码，按 [T,1,H] 存放，在批次维共享。
            #    缓冲区随模型一起移动到 CPU / GPU，不参与优化。
            position = torch.arange(win_size, dtype=torch.float32).unsqueeze(1)
            freq = torch.exp(torch.arange(0, hidden_dim, 2, dtype=torch.float32)
                             * (-math.log(10000.0) / hidden_dim))
            pe = torch.zeros(win_size, 1, hidden_dim)
            pe[:, 0, 0::2] = torch.sin(position * freq)
            pe[:, 0, 1::2] = torch.cos(position * freq[:hidden_dim // 2])
            self.register_buffer("pos_encoding", pe, persistent=False)

            # True 的位置禁止注意。位置 t 仅能使用 0 到 t 的信息，包括当前时刻。
            mask = torch.ones(win_size, win_size, dtype=torch.bool).triu(diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

            # 3. 保留每层的输出，便于像原 LSTM 一样逐层取窗口末端特征。
            #    关闭 dropout，避免同一窗口在构球和训练时因随机失活产生不同表示。
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim, nhead=N_HEADS,
                    dim_feedforward=2 * hidden_dim, dropout=0.0,
                    activation="gelu", batch_first=False
                )
                for _ in range(num_layers)
            ])
        elif self.encoder_type == "lstm":
            self.lstm_encoder = nn.LSTM(
                input_size=feats, hidden_size=hidden_dim,
                num_layers=num_layers, batch_first=False
            )
        else:
            raise ValueError("Set ENCODER to 'transformer' or 'lstm' in models/GBOC.py")

        # 4. 沿用原始 GBOC 的重构头。三层、每层 32 维时，输入宽度为 96。
        self.out_linear = nn.Linear(num_layers * hidden_dim, feats)
        heads = f", heads={N_HEADS}" if self.encoder_type == "transformer" else ""
        print(f"[GBOC] encoder={self.encoder_type}{heads}, F={feats}, "
              f"window={win_size}, layers={num_layers}, H={hidden_dim}, "
              f"feature_dim={num_layers * hidden_dim}")

    def obtain_features(self, src):
        """构球、训练与打分共用此入口。最后一批可以少于 batch_size 个窗口。"""
        if (src.ndim != 3 or src.size(-1) != self.n_feats
                or not 1 <= src.size(0) <= self.n_window):
            raise ValueError(f"Expected [T <= {self.n_window}, B, {self.n_feats}], "
                             f"got {tuple(src.shape)}")
        if self.encoder_type == "lstm":
            _, (h_n, _) = self.lstm_encoder(src)
            return h_n.transpose(0, 1).reshape(src.size(1), -1)

        length = src.size(0)
        x = self.input_proj(src)                         # [T, B, F] -> [T, B, H]
        x = x + self.pos_encoding[:length].to(dtype=x.dtype)
        mask = self.causal_mask[:length, :length]
        last_states = []
        for layer in self.layers:
            x = layer(x, src_mask=mask)                 # [T, B, H]
            last_states.append(x[-1])                   # [B, H]
        return torch.cat(last_states, dim=1)             # [B, num_layers * H]

    def forward(self, src, tgt=None):
        # 继续接收原项目传入的 tgt，重构的是当前窗口末点，非下一时刻。
        features = self.obtain_features(src)
        recon = self.out_linear(features)
        return features, recon


@torch.no_grad()
def _build_gb_dataset(*args, **kwargs):
    """构建数据集时只需提取特征、计算粒球，无需保留所有窗口的计算图。"""
    return GB_ReconstructDataset(*args, **kwargs)


class GBOC(BaseDetector):
    def __init__(self,
                 win_size = 2,
                 feats = 2,
                 batch_size = 32,
                 epochs = 30,
                 patience = 10,
                 lr = 1e-4,
                 validation_size=0.2,
                 hidden_dim = 32,
                 num_layers = 3,
                 dis_mode = "ball",
                 alpha = 0.9,
                 ):
        super().__init__()

        self.__anomaly_score = None

        self.cuda = torch.cuda.is_available()
        self.device = get_device()  # Updated to use get_device() function

        self.dis_mode = dis_mode
        self.win_size = win_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.feats = feats
        self.validation_size = validation_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.alpha = alpha        

        self.model = GBOC_AD_Model(batch_size=self.batch_size, feats=self.feats, win_size=self.win_size, hidden_dim=self.hidden_dim, num_layers=self.num_layers).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 5, 0.9)
        self.criterion = nn.MSELoss()

        self.early_stopping = EarlyStoppingTorch(None, patience=patience)

        self.discrimination_criterion = nn.CrossEntropyLoss().to(self.device)

    def collect_features(self, train_loader):

        all_features = []
        for idx, (x, _, _) in enumerate(train_loader):
            if torch.isnan(x).any() or torch.isinf(x).any():
                print("Input data contains nan or inf")
                x = torch.nan_to_num(x)

            x = x.to(self.device)
            bs = x.shape[0]
            x = x.permute(1, 0, 2)
            feas = self.model.obtain_features(x)
            all_features.append(feas)

        all_features = torch.cat(all_features, dim=0)
        
        return all_features

    def update_GB_memories(self, train_loader, epoch=0):

        # granular-ball computing
        all_features = self.collect_features(train_loader)
        features = all_features.detach().cpu().numpy()     
        centers, gb_list, init_centers = func_granularball_computing(features, visual=False, labels=None)
        tsne_visualization(features, centers, gb_list, save_path=os.path.join("plots_results", "GBOC"), save_name="epoch_{}".format(epoch))

        self.centers = centers
        print("updated centers", np.shape(centers))

    def fit(self, data):
        best_val_loss = float('inf')
        best_model_state = None
        
        # Outer loop (total epochs)
        for epoch in range(1, self.epochs + 1):
            # Reset early stopping counter for each epoch
            patience_counter = 0
            epoch_best_val_loss = float('inf')
            
            tsTrain = data[:int((1-self.validation_size)*len(data))]
            tsValid = data[int((1-self.validation_size)*len(data)):]

            trainset = _build_gb_dataset(tsTrain, self.model, dis_mode=self.dis_mode, window_size=self.win_size)
            train_loader = DataLoader(
                dataset=trainset,
                batch_size=self.batch_size,
                shuffle=True
            )
            
            validset = _build_gb_dataset(tsValid, self.model, dis_mode=self.dis_mode, gb_centers=trainset.gb_centers, window_size=self.win_size)
            valid_loader = DataLoader(
                dataset=validset,
                batch_size=self.batch_size,
                shuffle=False
            )

            N_balls = np.shape(trainset.gb_centers)[0]
            self.dis_linear = nn.Linear(self.num_layers*self.hidden_dim, N_balls).to(self.device)
            
            # self.update_GB_memories(train_loader, epoch=0)

            # print(np.shape(features), np.shape(centers))
            # raise Exception(">>>>")

            centers = trainset.gb_centers
            centers = torch.tensor(centers).to(self.device)

            # Inner loop (fine-tuning for each epoch)
            for epoch2 in range(1, 11):
                self.model.train(mode=True)
                avg_loss = 0
                loop = tqdm.tqdm(
                    enumerate(train_loader), total=len(train_loader), leave=True
                )
                for idx, (x, _, gb_y) in loop:                
                    if torch.isnan(x).any() or torch.isinf(x).any():
                        print("Input data contains nan or inf")
                        x = torch.nan_to_num(x)

                    gb_y = gb_y.to(self.device)

                    x = x.to(self.device)
                    bs = x.shape[0]
                    x = x.permute(1, 0, 2) 
                    # x: torch.Size([10, 128, 1])
                    # print(">>>>>", np.shape(x))
                    # raise Exception(">>>>")
                    
                    elem = x[-1, :, :]  # [B, F]，与重构输出一致

                    self.optimizer.zero_grad()
                    z, x_bar = self.model(x, elem)
                    # loss = (1 / epoch) * self.criterion(z[0], elem) + (1 - 1 / epoch) * self.criterion(z[1], elem)
                    
                    # Training stage
                    loss1 = self.criterion(x_bar, elem)  # Reconstruction loss
                    feas = z  # 复用 forward 的特征，避免对同一批窗口重复编码
                    """
                    # print(np.shape(z), self.hidden_dim, N_balls)
                    """
                    # Use cross entropy instead of MSE
                    # output = self.dis_linear(feas)
                    # loss2 = self.discrimination_criterion(output, gb_y) 
                    
                    # Use MSE instead of cross entropy
                    loss2 = F.mse_loss(feas, centers[gb_y])
                    # loss = loss1
                    # loss = loss2
                    a = self.alpha  # Use instance variable instead of fixed value
                    loss = a * loss1 + (1 - a) * loss2
                    # raise Exception('>>>>', np.shape(feas), np.shape())
        
                    loss.backward()

                    self.optimizer.step()
                    avg_loss += loss.cpu().item()
                    loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                    loop.set_postfix(loss=loss.item(), avg_loss=avg_loss / (idx + 1))

                if torch.isnan(loss):
                    print(f"Loss is nan at epoch {epoch}")
                    break

                if len(valid_loader) > 0:
                    self.model.eval()
                    avg_loss_val = 0
                    loop = tqdm.tqdm(
                        enumerate(valid_loader), total=len(valid_loader), leave=True
                    )
                    with torch.no_grad():
                        for idx, (x, _, gb_y) in loop:      

                            if torch.isnan(x).any() or torch.isinf(x).any():
                                print("Input data contains nan or inf")
                                x = torch.nan_to_num(x)

                            gb_y = gb_y.to(self.device)

                            x = x.to(self.device)
                            # x = x.unsqueeze(-1)
                            bs = x.shape[0]
                            x = x.permute(1, 0, 2)
                            elem = x[-1, :, :]  # [B, F]，与重构输出一致

                            self.optimizer.zero_grad()
                            z, x_bar = self.model(x, elem)

                            # =====================================================
                            # loss = (1 / epoch) * self.criterion(z[0], elem) + (1 - 1 / epoch) * self.criterion(z[1], elem)
                            # Use cross entropy instead of MSE
                            loss1 = self.criterion(x_bar, elem)
                            """
                            output = self.dis_linear(z)
                            loss2 = self.discrimination_criterion(output, gb_y)
                            """ 

                            # loss = loss2
                            
                            # Validation stage
                            feas = z  # 复用 forward 的特征，避免对同一批窗口重复编码
                            loss2 = F.mse_loss(feas, centers[gb_y])
                            # loss = loss1
                            # loss = loss2
                            loss = self.alpha * loss1 + (1 - self.alpha) * loss2
                            # loss = loss1 + loss2

                            avg_loss_val += loss.cpu().item()
                            loop.set_description(f"Validation Epoch [{epoch}/{self.epochs}]")
                            loop.set_postfix(loss=loss.item(), avg_loss_val=avg_loss_val / (idx + 1))

                # self.update_GB_memories(train_loader, epoch=epoch)

                self.scheduler.step()
                if len(valid_loader) > 0:
                    avg_loss = avg_loss_val / len(valid_loader)
                else:
                    avg_loss = avg_loss / len(train_loader)
                    
                # Early stopping check, but only for the current epoch's fine-tuning loop
                if avg_loss < epoch_best_val_loss:
                    epoch_best_val_loss = avg_loss
                    patience_counter = 0
                    # Save the best model state for the current epoch
                    epoch_best_model = copy.deepcopy(self.model.state_dict())
                else:
                    patience_counter += 1
                    print(f"EarlyStopping counter: {patience_counter} out of {self.early_stopping.patience}")
                    
                # If the early stopping condition is met, only end the current epoch's fine-tuning loop
                if patience_counter >= self.early_stopping.patience:
                    print(f"   Early stopping for epoch {epoch} <<<")
                    # Restore to the best model state for the current epoch
                    if epoch_best_model:
                        self.model.load_state_dict(epoch_best_model)
                    break
            
            # Update the global best model if the current epoch's best model is better
            if epoch_best_val_loss < best_val_loss:
                best_val_loss = epoch_best_val_loss
                best_model_state = copy.deepcopy(self.model.state_dict())
                print(f"New global best model found with validation loss: {best_val_loss:.6f}")
        
        # After training, load the global best model
        if best_model_state:
            print(f"Loading best model with validation loss: {best_val_loss:.6f}")
            self.model.load_state_dict(best_model_state)

    def decision_function(self, data):

        testset = _build_gb_dataset(data, self.model, dis_mode=self.dis_mode, window_size=self.win_size)
        test_loader = DataLoader(
            dataset=testset,
            batch_size=self.batch_size,
            shuffle=False
        )

        self.model.eval()
        scores = []
        loop = tqdm.tqdm(enumerate(test_loader), total=len(test_loader), leave=True)

        centers = testset.gb_centers

        with torch.no_grad():
            for idx, (x, _, gb_y) in loop:

                gb_y = gb_y.to(self.device)

                x = x.to(self.device)
                bs = x.shape[0]
                x = x.permute(1, 0, 2)
                elem = x[-1, :, :]  # [B, F]，与重构输出一致
                # breakpoint()
                # z, x_bar = self.model(x, elem)
                # loss = torch.mean(F.mse_loss(x_bar, elem, reduction="none")[0], axis=-1)
                
                # =====================================
                # use memory for detection
                feas = self.model.obtain_features(x).cpu().numpy()
                score = calculate_anomaly_scores(feas, centers)

                # print((128, 96) (947, 96))
                # torch.Size([128, 96]) (947, 96)

                # raise Exception(">>>>>>>>")

                # print("111111111111111", np.shape(score))
                scores.append(score)

        # scores = torch.cat(scores, dim=0)
        scores = np.concatenate(scores, axis=0)
        # scores = scores.numpy()
        # print(np.max(scores), np.min(scores))
        # raise Exception(">>>>")

        self.__anomaly_score = scores

        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array([self.__anomaly_score[0]]*math.ceil((self.win_size-1)/2) + list(self.__anomaly_score) + [self.__anomaly_score[-1]]*((self.win_size-1)//2))
        
        return self.__anomaly_score

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def param_statistic(self, save_file):
        pass


def calculate_anomaly_scores(features, centers):
    """
    根据特征矩阵和粒球中心矩阵，为每个特征点分配最近的粒球中心标签（矩阵形式实现）

    参数:
    features: numpy数组，形状为 (N, D)，表示 N 个样本，每个样本有 D 维特征
    centers: numpy数组，形状为 (C, D)，表示 C 个粒球中心，每个中心有 D 维特征

    返回:
    labels: numpy数组，形状为 (N,)，表示每个样本所属的粒球中心的索引
    """
    # 欧氏距离的平方可以通过以下公式向量化计算：
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 * x · c^T

    # print(np.shape(features), np.shape(centers))

    # 计算 ||x||^2，形状 (N, 1)
    features_squared = np.sum(features**2, axis=1, keepdims=True)

    # 计算 ||c||^2，形状 (1, C)
    centers_squared = np.sum(centers**2, axis=1, keepdims=True).T

    # 计算 x · c^T，形状 (N, C)
    cross_term = np.dot(features, centers.T)

    # 欧氏距离的平方矩阵，形状 (N, C)
    squared_distances = features_squared + centers_squared - 2 * cross_term

    # 取平方根得到欧氏距离（可选，如果只需要比较大小可以不取）
    squared_distances = np.maximum(squared_distances, 0)
    distances = np.sqrt(squared_distances)

    # 对于每个样本，找到距离最小的中心作为其标签
    # print(">>> distances", np.shape(distances)) (128, 947)
  
    # data = distances

    # # 第一步：按列归一化（min-max normalization）
    # # 避免除以0，加上一个很小的epsilon
    # epsilon = 1e-8
    # col_min = data.min(axis=0)
    # col_max = data.max(axis=0)
    # normalized = (data - col_min) / (col_max - col_max + epsilon)

    # # 第二步：对每一行进行排序
    # sorted_rows = np.sort(normalized, axis=1)

    # # 第三步：计算每一行相邻元素差值的最大值
    # differences = np.diff(sorted_rows, axis=1)  # 计算相邻差值
    # max_diff_per_row = np.max(differences, axis=1)  # 每行的最大差值
    # # max_diff_per_row = torch.tensor(max_diff_per_row).unsqueeze(1)
    # max_diff_per_row = np.expand_dims(max_diff_per_row, axis=1)

    # return max_diff_per_row

    distances = np.min(distances, axis=1)

    return distances


# MIT License
# 
# Copyright (c) 2025 Peng Liang
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
