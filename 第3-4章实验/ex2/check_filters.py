"""核对滤波实现，并生成灰度差异、噪声抑制及参数对照数据。"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, median_filter as reference_median
from scipy.signal import convolve2d
import tifffile

from conv import conv
from gauss_filter import gaussian_kernel
from median_filter import median_conv

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / '实验图片2'
REPORT = ROOT / '实验报告'
FIG = REPORT / 'figures'


def as_uint8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei'], 'axes.unicode_minus': False})
    rng = np.random.default_rng(2026)
    sample = rng.normal(size=(13, 17))
    errors = []
    for shape in [(2, 4), (3, 3), (5, 3)]:
        kernel = rng.normal(size=shape)
        actual = conv(sample, kernel)
        expected = convolve2d(sample, kernel, mode='full', boundary='fill')
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        errors.append(float(np.max(np.abs(actual - expected))))
    for size in [3, 5, 7]:
        kernel = gaussian_kernel(size, 1 if size == 3 else 1.5)
        p = size // 2
        actual = conv(sample, kernel)[p:p+13, p:p+17]
        np.testing.assert_allclose(actual, convolve2d(sample, kernel, mode='same'), atol=1e-12)
        np.testing.assert_array_equal(median_conv(sample, size),
                                      reference_median(sample, size=size, mode='constant', cval=0))
    clean = tifffile.imread(SRC / 'original_pattern.tif').astype(float)
    noisy = tifffile.imread(SRC / 'gaussian-noise.tif').astype(float)
    # 在无噪图三个常量区域向内收缩4像素，排除结构边缘与外边界。
    masks = {str(level): binary_erosion(clean == level, iterations=4) for level in [0, 127, 229]}
    baseline = {
        'input': noisy,
        'gaussian3': as_uint8(convolve2d(noisy, gaussian_kernel(3, 1), mode='same')),
        'median3': as_uint8(median_conv(noisy, 3)),
    }
    region_stats = {name: {level: {'pixels': int(mask.sum()),
                                   'mean': float(a[mask].mean()),
                                   'std': float(a[mask].std())}
                           for level, mask in masks.items()}
                    for name, a in baseline.items()}
    x = clean[np.logical_or.reduce(list(masks.values()))]
    y = noisy[np.logical_or.reduce(list(masks.values()))]
    gain, offset = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
    metrics = []
    for name, refname in [('gaussian-noise', 'original_pattern'),
                           ('salt-pepper-noise', 'original_pattern'),
                           ('ckt-board-gauss-var-400', 'ckt-board-orig')]:
        a = tifffile.imread(SRC / f'{name}.tif').astype(float)
        ref = tifffile.imread(SRC / f'{refname}.tif').astype(float)
        assert a.shape == ref.shape
        outputs = {'input': a,
                   'gaussian3': as_uint8(convolve2d(a, gaussian_kernel(3, 1), mode='same')),
                   'median3': as_uint8(median_conv(a, 3))}
        for method, b in outputs.items():
            mse = float(np.mean((b.astype(float) - ref)**2))
            metrics.append({'image': name, 'method': method, 'mse': mse,
                            'mae': float(np.mean(np.abs(b.astype(float)-ref))),
                            'psnr': float(10*np.log10(255**2/mse))})
    variations = [('原图', noisy)]
    for size, sigma in [(3, 1), (5, 1.5), (7, 2)]:
        a = as_uint8(convolve2d(noisy, gaussian_kernel(size, sigma), mode='same'))
        variations.append((f'高斯：{size}×{size}，σ={sigma}', a))
        tifffile.imwrite(FIG / f'gaussian_noise_gaussian_k{size}.tif', a)
    for size in [3, 5, 7]:
        a = as_uint8(median_conv(noisy, size))
        variations.append((f'中值：{size}×{size}', a))
        tifffile.imwrite(FIG / f'gaussian_noise_median_k{size}.tif', a)
    variations.append(('无噪参考（灰度基底不同）', clean))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), layout='constrained')
    parameter_stats = []
    for ax, (name, a) in zip(axes.flat, variations):
        ax.imshow(a, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(name); ax.axis('off')
        parameter_stats.append({'name': name, 'background_std': float(a[masks['0']].std()),
                                'background_mean': float(a[masks['0']].mean())})
    fig.savefig(FIG / 'gaussian_noise_parameters.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    data = {'validation': {'max_convolution_error': max(errors), 'median_exact_match': True,
                            'reference_implementations_match': True},
            'region_stats': region_stats, 'gray_mapping': {'gain': float(gain), 'offset': float(offset)},
            'metrics': metrics, 'parameters': parameter_stats}
    (REPORT / 'filter_diagnostics.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    # 与参考图比较的数值包含灰度基底差异，不能单独解释为残余噪声。
    rows = []
    labels = {'gaussian-noise': '几何图形：高斯', 'salt-pepper-noise': '几何图形：椒盐',
              'ckt-board-gauss-var-400': '电路板：高斯'}
    methods = {'input': '输入', 'gaussian3': '高斯滤波', 'median3': '中值滤波'}
    for row in metrics:
        rows.append(f"{labels[row['image']]} & {methods[row['method']]} & {row['mae']:.2f} & {row['psnr']:.2f}" + r'\\')
    (FIG / 'filter_metrics_rows.tex').write_text('\n'.join(rows), encoding='utf-8')
    rows = []
    for level in ['0', '127', '229']:
        stats = [region_stats[name][level] for name in baseline]
        rows.append(level + ' & ' + ' & '.join(f"{v['mean']:.2f}/{v['std']:.2f}" for v in stats) + r'\\')
    (FIG / 'filter_regions_rows.tex').write_text('\n'.join(rows), encoding='utf-8')
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
