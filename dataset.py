import os
import glob
import numpy as np
import torch
import pydicom
import scipy.ndimage
import pandas as pd
from skimage.transform import resize

import logging
import random
# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class CT3DDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, id_label_csv, max_slices=512,
                 voxel_size=(2.0, 0.8, 0.8), cache_dir=None,
                 img_size=(128, 128), verbose=False,
                 aux_feature_size=50):
        """
        修复后的CT3D数据集加载器
        """
        np.random.seed(2025)
        random.seed(2025)
        self.root_dir = root_dir
        self.id_label_csv = id_label_csv
        self.max_slices = max_slices
        self.voxel_size = np.array(voxel_size)
        self.cache_dir = cache_dir
        self.img_size = img_size
        self.verbose = verbose
        self.logger = logging.getLogger('CT3DDataset')

        # 目标图像尺寸
        self.height, self.width = self.img_size

        # 加载ID标签映射
        self.aux_feature_size = aux_feature_size
        self._load_id_labels_and_features()

        # 扫描患者目录
        self._scan_patient_dirs()

        self.logger.info(f"初始化数据集完成: {len(self.patient_data)} 名患者")
        self.logger.info(f"目标尺寸: Z={max_slices}, H={self.height}, W={self.width}")

    # ------------------------------------------------------------------
    # 新增的公开方法 – 用于切片级访问
    # ------------------------------------------------------------------
    def get_volume(self, patient_idx):
        """获取预处理后的 3D 体积 (D, H, W) numpy array"""
        return self._load_patient_volume(patient_idx)

    def get_slice(self, patient_idx, slice_idx):
        """获取单个 2D 切片 (H, W) numpy array（已标准化）"""
        volume = self.get_volume(patient_idx)
        return volume[slice_idx]

    def get_num_slices(self, patient_idx):
        """返回体积的切片总数（含可能填充的 0 切片）"""
        volume = self.get_volume(patient_idx)
        return volume.shape[0]

    def _scan_patient_dirs(self):
        """扫描患者目录并处理ID匹配"""
        self.patient_data = []

        patient_dirs = list(glob.iglob(os.path.join(self.root_dir, '*')))
        self.logger.info(f"在 {self.root_dir} 中找到 {len(patient_dirs)} 个目录")

        valid_count = 0
        invalid_ids = []

        for p_dir in patient_dirs:
            if not os.path.isdir(p_dir):
                continue

            patient_id = os.path.basename(p_dir).strip()

            if patient_id not in self.id_labels:
                if patient_id != '':
                    invalid_ids.append(patient_id)
                continue

            label = self.id_labels[patient_id]
            features = self.id_features[patient_id]
            if label == -1:
                self.logger.warning(f"患者 {patient_id} 有无效标签(-1)，跳过")
                continue

            # 收集DICOM路径
            dicom_paths = []
            for root, _, files in os.walk(p_dir):
                for file in files:
                    if file.lower().endswith('.dcm'):
                        dicom_paths.append(os.path.join(root, file))

            if not dicom_paths:
                self.logger.warning(f"患者 {patient_id} 没有DICOM文件，跳过")
                continue

            # 设置缓存路径
            cache_file = None
            if self.cache_dir:
                cache_file = os.path.join(self.cache_dir, f"{patient_id}.npy")
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)

            self.patient_data.append({
                'id': patient_id,
                'dir': p_dir,
                'dicom_paths': sorted(dicom_paths),
                'label': label,
                'cache_file': cache_file,
                'features': features
            })
            valid_count += 1

        self.logger.info(f"有效患者数量: {valid_count}, 无效ID数: {len(invalid_ids)}")
        if invalid_ids:
            self.logger.warning(f"前5个无效ID: {invalid_ids[:5]}")

    def __len__(self):
        return len(self.patient_data)

    def check_dimensions(self):
        """验证所有样本尺寸是否一致"""
        print(f"数据集尺寸检查开始...")
        if not self.patient_data:
            print("无患者数据可检查")
            return False

        all_shapes = []

        for i in range(min(len(self), 10)):  # 检查前10个样本节省时间
            vol = self._load_patient_volume(i)
            vol_shape = vol.shape

            if isinstance(vol_shape, tuple):
                all_shapes.append(vol_shape)
            else:
                print(f"错误: 在索引 {i} 发现无效形状 {vol_shape}")

            if i > 0 and all_shapes[i] != all_shapes[0]:
                print(f"尺寸不一致: 索引 0 = {all_shapes[0]}, 索引 {i} = {all_shapes[i]}")
                return False

        if len(set(all_shapes)) == 1:
            print(f"所有检查的样本尺寸一致: {all_shapes[0]}")
            return True
        return False

    def _load_and_stack_dicoms(self, dicom_paths):
        """从DICOM文件加载并堆叠体积数据"""
        slices = []
        positions = []
        slices_info = []  # 存储每个切片的元数据
        position = 0.0

        # 第一步：加载所有基础数据
        for path in dicom_paths:
            try:
                # print(path)
                ds = pydicom.dcmread(path)
                img = ds.pixel_array.astype(np.float32)

                # DICOM标准化
                if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                    img = img * ds.RescaleSlope + ds.RescaleIntercept

                slices.append(img)

                # 获取位置信息
                position = position + 1
                #
                # if hasattr(ds, 'ImagePositionPatient'):
                #     position = float(ds.ImagePositionPatient[2])
                # elif hasattr(ds, 'SliceLocation'):
                #     position = float(ds.SliceLocation)
                # print(position)
                positions.append(position)

                # 存储关键元数据
                slices_info.append({
                    'SliceThickness': float(getattr(ds, 'SliceThickness', 1.0)),
                    'PixelSpacing': list(map(float, getattr(ds, 'PixelSpacing', [1.0, 1.0])))
                })

            except Exception as e:
                print(f"加载DICOM文件时出错 {path}: {str(e)}")
                continue

        # 如果找到的切片少于 max_slices/10，跳过此患者
        if len(slices) < self.max_slices // 10:
            raise ValueError(f"不足的DICOM切片: {len(slices)} < {self.max_slices // 10}")

        # 第二步：计算平均体素尺寸
        if not slices_info:
            raise ValueError("无有效的元数据可用")

        z_thickness = np.mean([info.get('SliceThickness', 1.0) for info in slices_info])
        pixel_spacing = np.mean([info.get('PixelSpacing', [1.0, 1.0]) for info in slices_info], axis=0)

        # 第三步：排序切片
        sorted_indices = np.argsort(positions)
        sorted_slices = [slices[i] for i in sorted_indices]

        # 第四步：堆叠为3D体积
        volume = np.stack(sorted_slices, axis=0)

        # 返回体积和元数据
        return volume, {
            'z_thickness': z_thickness,
            'pixel_spacing': pixel_spacing,
            'num_slices': len(slices)
        }

    def _resample_volume(self, volume, metadata):
        """重采样体积到目标体素尺寸"""
        if volume.size == 0:
            raise ValueError("无法对空体积进行重新采样")

        # 获取当前体素尺寸
        current_z_thickness = metadata.get('z_thickness', 5.0)
        current_pixel_spacing = metadata.get('pixel_spacing', [1.0, 1.0])

        if current_z_thickness <= 0:
            current_z_thickness = 5.0  # 默认厚度

        # 计算重新采样因子
        z_factor = self.voxel_size[0] / current_z_thickness
        y_factor = self.voxel_size[1] / current_pixel_spacing[0]
        x_factor = self.voxel_size[2] / current_pixel_spacing[1]

        # 安全计算新尺寸
        new_depth = max(1, int(volume.shape[0] * z_factor))
        new_height = max(1, int(volume.shape[1] * y_factor))
        new_width = max(1, int(volume.shape[2] * x_factor))

        try:
            # 使用 scipy 进行重新采样
            zoom_factors = [z_factor, y_factor, x_factor]
            resampled_vol = scipy.ndimage.zoom(
                volume,
                zoom_factors,
                order=1,  # 双线性插值
                mode='nearest'
            )
            return resampled_vol
        except Exception as e:
            # 后备方法
            print(f"体积重采样出错: {str(e)}，使用后备方法")
            return self._resample_manual(volume, z_factor, new_depth, new_height, new_width)

    def _resample_manual(self, volume, z_factor, new_depth, new_height, new_width):
        """手动重采样体积"""
        resampled_vol = np.zeros((new_depth, new_height, new_width), dtype=volume.dtype)

        for z in range(new_depth):
            src_z = min(int(z / z_factor), volume.shape[0] - 1)
            src_slice = volume[src_z]

            # 确保源切片至少有两个维度
            if len(src_slice.shape) == 2:
                resampled_vol[z] = resize(
                    src_slice,
                    (new_height, new_width),
                    order=1,
                    preserve_range=True
                )
            else:
                # 处理无效维度的紧急备份
                resampled_vol[z, :, :] = 0

        return resampled_vol

    def _normalize_volume1(self, volume):
        """CT扫描的标准化，保留HU值的相对关系"""
        # 简单的百分位剪裁
        p1 = np.percentile(volume, 1)
        p99 = np.percentile(volume, 99)
        if p99 > p1:  # 确保范围有效
            volume = np.clip(volume, p1, p99)

        # 转为0-1范围（不影响HU值解释）
        vmin = np.min(volume)
        vmax = np.max(volume)
        if vmax > vmin:  # 避免除以零
            volume = (volume - vmin) / (vmax - vmin)
        return volume


    def _normalize_volume(self, volume):
        """Standardize CT volumes using Hounsfield Unit (HU) limits"""
        # Clip HU values to the predefined range [-100, 500]
        hu_min = -150.0
        hu_max = 1000.0
        volume = np.clip(volume, hu_min, hu_max)
        # Scale to [0, 1] range
        volume = (volume - hu_min) / (hu_max - hu_min)
        return volume

    def _load_patient_volume(self, patient_idx):
        """加载患者体积数据，必要时进行预处理并缓存"""
        patient = self.patient_data[patient_idx]

        # 使用缓存
        if self.cache_dir and os.path.exists(patient['cache_file']):
            if self.verbose:
                print(f"加载缓存: {patient['cache_file']}")
            volume = np.load(patient['cache_file'])
            return volume

        try:
            # 加载堆叠的DICOM
            volume, metadata = self._load_and_stack_dicoms(patient['dicom_paths'])


            # 重新采样到统一的体素尺寸
            volume = self._resample_volume(volume, metadata)

            # 标准化
            volume = self._normalize_volume(volume)

            print(f"患者 {patient['id']} 切片长度: {metadata['num_slices']}")

        except Exception as e:
            print(f"处理患者 {patient['id']} 时出错: {str(e)}")
            # 创建空体积作为占位符
            volume = np.zeros((self.max_slices, self.height, self.width))

        # 确保所有体积具有相同的切片数量
        if volume.shape[0] > self.max_slices:
            indices = np.linspace(0, volume.shape[0] - 1, self.max_slices, dtype=int)
            volume = volume[indices]
        elif volume.shape[0] < self.max_slices:
            # pad_before = (self.max_slices - volume.shape[0]) // 2
            pad_after = self.max_slices - volume.shape[0] - 0
            volume = np.pad(
                volume,
                ((0, pad_after), (0, 0), (0, 0)),
                'constant',
                constant_values=0
            )

        # 统一空间尺寸
        if volume.shape[1] != self.height or volume.shape[2] != self.width:
            resampled = np.zeros((volume.shape[0], self.height, self.width))
            for i in range(volume.shape[0]):
                resampled[i] = resize(
                    volume[i],
                    (self.height, self.width),
                    anti_aliasing=True,
                    preserve_range=True
                )
            volume = resampled

        # 确保最终的体积有正确的维度 (depth, H, W)
        if len(volume.shape) != 3:
            logging.warning(f"患者 {patient['id']} 体积维度异常: {volume.shape}，尝试修复")

            # 尝试修复维度
            if len(volume.shape) == 2:  # 如果是2D图像
                volume = volume[np.newaxis, ...]  # 添加深度维度
            elif len(volume.shape) > 3:  # 如果有多余的维度
                volume = volume.squeeze()
                if len(volume.shape) > 3:
                    volume = volume[..., 0]  # 取第一个通道
            if len(volume.shape) != 3:
                # 最后手段：创建空体积
                volume = np.zeros((self.max_slices, self.height, self.width))
                logging.error(f"无法修复维度，使用全零体积")

        # 保存到缓存
        if self.cache_dir:
            if self.verbose:
                print(f"缓存生成: {patient['cache_file']}")
            np.save(patient['cache_file'], volume)

        return volume

    def _safe_load_dicom(self, path):
        """安全加载DICOM文件，处理可能的错误"""
        try:
            if not os.path.exists(path):
                self.logger.warning(f"DICOM文件不存在: {path}")
                return None

            ds = pydicom.dcmread(path)

            # 检查是否有像素数据
            if 'PixelData' not in ds:
                self.logger.warning(f"DICOM缺少像素数据: {path}")
                return None

            img = ds.pixel_array.copy().astype(np.float32)

            # DICOM标准化
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                img = img * float(ds.RescaleSlope) + float(ds.RescaleIntercept)

            # 检查非数值
            if np.isnan(img).any() or np.isinf(img).any():
                self.logger.warning(f"检测到NaN/Inf值: {path}")

            # 检查字符串值
            if any([isinstance(pixel, str) for pixel in img.flatten()]):
                self.logger.error(f"像素值中包含字符串: {path}")
                return None

            return img
        except Exception as e:
            self.logger.error(f"加载DICOM失败 {path}: {str(e)}")
            return None

    @staticmethod
    def collate_fn(batch):
        """自定义批处理函数"""
        volumes = torch.stack([item['volume'] for item in batch], dim=0)  # [batch, 1, depth, H, W]
        labels = torch.tensor([item['label'] for item in batch])
        depths = torch.cat([item['depth'] for item in batch], dim=0)
        features = torch.stack([item['features'] for item in batch], dim=0)  # [batch, 24]
        ids = [item['id'] for item in batch]  # 收集ID

        return {
            'volume': volumes,
            'label': labels,
            'depth': depths,
            'features': features,  # 添加特征张量
            'id': ids  # 返回ID列表
        }

    def __getitem__(self, idx):
        try:
            # 加载体积
            volume = self._load_patient_volume(idx)
            volume = np.expand_dims(volume, axis=0)
            volume_tensor = torch.tensor(volume, dtype=torch.float32)
            volume_depth = volume_tensor.shape[1]  # 实际切片数

            # 获取额外特征
            aux_features = self.patient_data[idx]['features']
            aux_tensor = torch.tensor(aux_features, dtype=torch.float32)

            if self.verbose and idx % 10 == 0:
                print(f"加载患者 {self.patient_data[idx]['id']}: "
                      f"体积尺寸={volume_tensor.shape}, 标签={self.patient_data[idx]['label']}")

            # 修正：使用 'id' 键获取ID
            sample_id = self.patient_data[idx]['id']

            return {
                'volume': volume_tensor,
                'features': aux_tensor,  # 修正变量名
                'label': self.patient_data[idx]['label'],  # 直接使用标签
                'depth': torch.tensor([volume_depth], dtype=torch.long),
                'id': sample_id
            }

        except Exception as e:
            print(f"处理索引 {idx} 时出错: {str(e)}")
            return {
                'volume': torch.zeros(1, self.max_slices, self.height, self.width),
                'label': -1,
                'depth': torch.tensor([self.max_slices], dtype=torch.long),
                'features': torch.zeros(self.aux_feature_size),
                'id': 'error_id'  # 确保有id字段
            }

    def _load_id_labels_and_features(self):
        """健壮的标签加载，自动尝试多种编码，支持 aux_feature_size=0"""
        self.all_id = []
        self.id_labels = {}
        self.id_features = {}
        try:
            # 尝试多种编码读取CSV
            encodings_to_try = ['utf-8', 'latin1', 'gbk', 'cp1252']
            df = None
            for enc in encodings_to_try:
                try:
                    df = pd.read_csv(self.id_label_csv, encoding=enc)
                    self.logger.info(f"CSV文件用编码 '{enc}' 成功读取")
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise RuntimeError(f"所有编码尝试均无法读取 {self.id_label_csv}")

            if 'id' in df.columns:
                for i, row in df.iterrows():
                    patient_id = str(row['id'])
                    label = int(row.get('label', -1))
                    if self.aux_feature_size > 0:
                        features = row.drop(['id', 'label']).values.astype(np.float32)
                        if len(features) != self.aux_feature_size:
                            self.logger.warning(f"患者 {patient_id} 特征维度错误: {len(features)}")
                            continue
                    else:
                        features = np.array([0.0], dtype=np.float32)
                    self.id_labels[patient_id] = label
                    self.id_features[patient_id] = features
                    self.all_id.append(patient_id)
            else:
                # 处理无列名的情况
                for i in range(len(df)):
                    row = df.iloc[i]
                    patient_id = str(row[0])
                    label = int(row[1])
                    if self.aux_feature_size > 0:
                        features = row.values[2:2 + self.aux_feature_size].astype(np.float32)
                    else:
                        features = np.array([0.0], dtype=np.float32)
                    if len(features) != self.aux_feature_size:
                        self.logger.warning(f"患者 {patient_id} 特征维度错误: {len(features)}")
                        continue
                    self.id_labels[patient_id] = label
                    self.id_features[patient_id] = features
                    self.all_id.append(patient_id)

        except Exception as e:
            self.logger.error(f"加载ID标签和特征文件出错: {str(e)}")
            raise