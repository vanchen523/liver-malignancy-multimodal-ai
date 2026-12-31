# BiGRUmodel.py
import torch
import torch.nn as nn

import torch
import torch.nn as nn


class BiGRUModel(nn.Module):
    """适合3D数据的BiGRU模型"""

    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.output_dimension = hidden_size * 2  # 双向GRU输出维度
        self.dropout = nn.Dropout(dropout)

        # 打印配置
        print(f"初始化BiGRU: input_size={input_size}, hidden_size={hidden_size}")

    def forward(self, x, lengths=None):
        """
        输入: [batch_size, seq_len, features]
        输出: [batch_size, hidden_size*2] (双向GRU的最终隐藏状态)
        """
        if lengths is not None:
            # 创建排序后的输入
            lengths = lengths.cpu()
            sorted_lengths, sorted_idx = torch.sort(lengths, descending=True)
            x_sorted = x[sorted_idx]

            # 打包序列提高效率
            packed = nn.utils.rnn.pack_padded_sequence(
                x_sorted, sorted_lengths, batch_first=True, enforce_sorted=True)

            # GRU处理
            packed_output, hidden = self.gru(packed)

            # 解包
            # output, _ = nn.utils.rnn.pad_packed_sequence(
            #    packed_output, batch_first=True, total_length=x.size(1))

            # 获取最终隐藏状态 (num_layers * num_directions, batch, hidden_size)
            hidden = torch.cat([
                hidden[-2, :, :],  # 最后一层正向GRU
                hidden[-1, :, :]  # 最后一层逆向GRU
            ], dim=1)  # [batch, hidden_size*2]

            # 恢复原始顺序
            _, unsorted_idx = torch.sort(sorted_idx)
            hidden = hidden[unsorted_idx]

        else:
            # 无需打包的直接处理
            output, hidden = self.gru(x)
            # 取最后时间步的双向隐藏状态
            hidden = torch.cat([
                hidden[-2, :, :],  # 最后一个时间步的正向GRU
                hidden[-1, :, :]  # 最后一个时间步的逆向GRU
            ], dim=1)  # [batch, hidden_size*2]

        return self.dropout(hidden)


# class BiGRUModel(nn.Module):
#     def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.4,
#                  bidirectional=True, proj_size=0):
#         """
#         双向GRU模型，用于序列建模
#
#         参数:
#             input_size: 输入特征维度
#             hidden_size: GRU隐藏层大小
#             num_layers: GRU层数
#             dropout: Dropout率
#             bidirectional: 是否使用双向
#             proj_size: 投影层大小(0表示不使用投影层)
#         """
#         super().__init__()
#
#         # 基本配置
#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.bidirectional = bidirectional
#         self.output_size = hidden_size * 2 if bidirectional else hidden_size
#         self.proj_size = proj_size
#
#         # GRU层
#         self.gru = nn.GRU(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout,
#             bidirectional=bidirectional
#         )
#
#         # 可选的投影层
#         if proj_size > 0:
#             self.proj_layer = nn.Sequential(
#                 nn.Linear(self.output_size, proj_size),
#                 nn.ReLU(),
#                 nn.Dropout(dropout / 2)
#             )
#             self.output_size = proj_size
#         else:
#             self.proj_layer = nn.Identity()
#
#     def forward(self, x, lengths=None):
#         """
#         前向传播
#
#         输入:
#             x: 序列张量 (batch_size, seq_len, input_size)
#             lengths: 各序列实际长度 (batch_size,)
#
#         输出:
#             序列表示 (batch_size, output_size)
#         """
#         # 处理变长序列（如果提供长度信息）
#         if lengths is not None:
#             # 按长度排序
#             sorted_lengths, sorted_idx = torch.sort(lengths, descending=True)
#             _, unsorted_idx = torch.sort(sorted_idx)
#
#             # 打包序列
#             x_sorted = x[sorted_idx]
#             packed_x = nn.utils.rnn.pack_padded_sequence(
#                 x_sorted,
#                 sorted_lengths.cpu(),
#                 batch_first=True
#             )
#
#             # GRU处理
#             packed_out, _ = self.gru(packed_x)
#
#             # 解包序列
#             out, _ = nn.utils.rnn.pad_packed_sequence(
#                 packed_out,
#                 batch_first=True,
#                 total_length=x.size(1)
#             )
#
#             # 恢复原始顺序
#             out = out[unsorted_idx]
#
#             # 获取最后有效时间步的输出
#             max_length = out.size(1)
#             mask = (torch.arange(max_length, device=lengths.device)
#                     < lengths.unsqueeze(1)).float()
#             mask = mask.unsqueeze(2).expand(-1, -1, self.output_size)
#
#             # 提取有效输出
#             valid_out = out * mask
#             hidden_state = valid_out.sum(1) / lengths.unsqueeze(1)
#         else:
#             # 处理等长序列
#             out, _ = self.gru(x)
#
#             # 获取最后时间步的输出
#             hidden_state = out[:, -1, :]
#
#         # 应用投影层
#         return self.proj_layer(hidden_state)
#
#     @property
#     def output_dimension(self):
#         """返回输出维度"""
#         return self.output_size
