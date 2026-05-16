import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib import cm
import math

def plot_feature(feature, title):
    """Trực quan hóa bản đồ đặc trưng từ ResNet50"""
    try:
        # Chuyển tensor thành numpy
        if hasattr(feature, 'cpu'):
            fmap = feature[0].cpu().detach().numpy()
        else:
            fmap = np.array(feature[0])
        
        # Xử lý GlobalAvgPool (1x1)
        # Shape: (2048, 1, 1) hoặc (512, 1, 1)
        if len(fmap.shape) == 3 and fmap.shape[1] == 1 and fmap.shape[2] == 1:
            # Trường hợp GlobalAvgPool
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            fig.patch.set_facecolor('#f8f9fa')
            
            # Trích xuất vector đặc trưng
            features_1d = fmap.squeeze()  # Shape: (num_features,)
            num_features = len(features_1d)
            
            # Chuẩn hóa
            features_1d_norm = (features_1d - features_1d.min()) / (features_1d.max() - features_1d.min() + 1e-6)
            
            # Biểu đồ cột đặc trưng
            top_n = min(64, num_features)
            colors_bar = plt.cm.viridis(np.linspace(0, 1, top_n))
            x_pos = np.arange(top_n)
            ax1.bar(x_pos, features_1d_norm[:top_n], color=colors_bar, edgecolor='#667eea', linewidth=0.7)
            ax1.set_xlabel(f'Chỉ số ({top_n} của {num_features})', fontsize=11, fontweight='bold', color='#667eea')
            ax1.set_ylabel('Kích hoạt chuẩn hóa', fontsize=11, fontweight='bold', color='#667eea')
            ax1.set_title('Kích hoạt', fontsize=12, fontweight='bold', color='#667eea')
            ax1.grid(axis='y', alpha=0.3, linestyle='--')
            ax1.set_facecolor('#f0f0f0')
            ax1.set_xlim(-0.5, top_n-0.5)
            
            # Bản đồ nhiệt - tính kích thước grid
            # Tìm thừa số gần hình vuông
            sqrt_n = int(math.sqrt(num_features))
            grid_h = sqrt_n
            grid_w = (num_features + sqrt_n - 1) // sqrt_n
            
            # Đệm nếu cần
            padded_size = grid_h * grid_w
            if padded_size > num_features:
                features_padded = np.pad(features_1d_norm, (0, padded_size - num_features), mode='constant', constant_values=0)
            else:
                features_padded = features_1d_norm
            
            features_grid = features_padded.reshape(grid_h, grid_w)
            
            im = ax2.imshow(features_grid, cmap='viridis', aspect='auto', interpolation='nearest')
            ax2.set_xlabel('Nhóm đặc trưng', fontsize=11, fontweight='bold', color='#667eea')
            ax2.set_ylabel('Phần đặc trưng', fontsize=11, fontweight='bold', color='#667eea')
            ax2.set_title(f'{num_features} đặc trưng ({grid_h}×{grid_w})', fontsize=12, fontweight='bold', color='#667eea')
            
            cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            cbar.ax.set_ylabel('Kích hoạt', fontsize=10, color='#667eea')
            
            # Thêm text giải thích
            fig.text(0.5, 0.02, 
                    f'⚠️ Global Pool: {grid_h}×{grid_w}={padded_size} → {num_features} đặc trưng toàn bộ ảnh',
                    ha='center', fontsize=10, style='italic', 
                    bbox=dict(boxstyle='round', facecolor='#fff3cd', alpha=0.8),
                    fontweight='bold', color='#cc6600')
            
            plt.suptitle(title, fontsize=14, fontweight='bold', color='#667eea', y=0.98)
            plt.tight_layout(rect=[0, 0.05, 1, 0.96])
            
            return fig
        
        # Xử lý các tầng khác
        if len(fmap.shape) == 3:
            # Nhiều channels
            num_channels = fmap.shape[0]
            
            if num_channels >= 16:
                # Lưới 2×2 đại diện
                fig, axes = plt.subplots(2, 2, figsize=(10, 8))
                fig.patch.set_facecolor('#f8f9fa')
                
                indices = [0, num_channels // 3, 2 * num_channels // 3, num_channels - 1]
                
                for idx, ax in enumerate(axes.flat):
                    ch_idx = indices[idx]
                    im_data = fmap[ch_idx]
                    im_data = (im_data - im_data.min()) / (im_data.max() - im_data.min() + 1e-6)
                    
                    im = ax.imshow(im_data, cmap='viridis', interpolation='bilinear')
                    ax.set_title(f'Channel {ch_idx}/{num_channels}', fontsize=10, fontweight='bold', color='#667eea')
                    ax.axis('off')
                    
                    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.ax.tick_params(labelsize=8)
                
                fig.suptitle(title, fontsize=14, fontweight='bold', color='#667eea', y=0.98)
                plt.tight_layout()
                
            else:
                # Hiển thị tất cả channels
                fig, axes = plt.subplots(1, num_channels, figsize=(12, 3))
                fig.patch.set_facecolor('#f8f9fa')
                
                if num_channels == 1:
                    axes = [axes]
                
                for idx, ax in enumerate(axes):
                    im_data = fmap[idx]
                    im_data = (im_data - im_data.min()) / (im_data.max() - im_data.min() + 1e-6)
                    
                    im = ax.imshow(im_data, cmap='viridis', interpolation='bilinear')
                    ax.set_title(f'Channel {idx}', fontsize=10, fontweight='bold', color='#667eea')
                    ax.axis('off')
                
                fig.suptitle(title, fontsize=14, fontweight='bold', color='#667eea', y=0.98)
                plt.tight_layout()
        
        else:
            # 1 channel
            fig, ax = plt.subplots(figsize=(8, 6))
            fig.patch.set_facecolor('#f8f9fa')
            
            fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-6)
            
            im = ax.imshow(fmap, cmap='viridis', interpolation='bilinear')
            ax.set_title(title, fontsize=14, fontweight='bold', color='#667eea', pad=15)
            ax.axis('off')
            
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.set_ylabel('Mức kích hoạt', fontsize=10, color='#667eea')
            cbar.ax.tick_params(labelsize=9)
            
            plt.tight_layout()
        
        return fig
    
    except Exception as e:
        print(f"Lỗi: {e}")
        import traceback
        traceback.print_exc()
        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_facecolor('#f8f9fa')
        ax.text(0.5, 0.5, f"Lỗi: {str(e)}", ha='center', va='center', 
                fontsize=12, color='red', transform=ax.transAxes)
        ax.set_title(title, fontsize=14, fontweight='bold', color='#667eea')
        ax.axis('off')
        return fig