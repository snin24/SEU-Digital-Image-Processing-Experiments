from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile


def main():
    script_dir = Path(__file__).resolve().parent
    input_dir = script_dir.parent / '实验图片2'
    output_dir = script_dir / 'out'
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    images = [
        ('gaussian-noise', '几何图形：高斯噪声', 'original_pattern'),
        ('salt-pepper-noise', '几何图形：椒盐噪声', 'original_pattern'),
        ('ckt-board-gauss-var-400', '电路板：高斯噪声', 'ckt-board-orig'),
        ('ckt_board_saltpep_prob_pt05', '电路板：椒盐噪声', 'ckt-board-orig'),
    ]
    fig, axes = plt.subplots(len(images), 4, figsize=(13, 12), layout='constrained')

    for row, (name, label, reference) in enumerate(images):
        size, sigma, median_size = (7, 1.1, 7) if name == "gaussian-noise" else (5, 1.5, 5)
        titles = ["噪声输入", f"高斯滤波（{size}×{size}，σ={sigma}）", f"中值滤波（{median_size}×{median_size}）", "无噪参考"]
        paths = [
            input_dir / f'{name}.tif',
            output_dir / f'{name}_gaussian_filter.tif',
            output_dir / f'{name}_median_filter.tif',
            input_dir / f'{reference}.tif',
        ]
        for col, path in enumerate(paths):
            img = tifffile.imread(path)
            axes[row, col].imshow(img, cmap='gray', vmin=0, vmax=255,
                                  interpolation='nearest')
            axes[row, col].set_title(f'{label}\n{titles[col]}')
            axes[row, col].axis('off')

    output_path = output_dir / 'filter_comparison.png'
    fig.savefig(output_path, dpi=180, facecolor='white')
    plt.close(fig)
    print(output_path)


if __name__ == '__main__':
    main()
