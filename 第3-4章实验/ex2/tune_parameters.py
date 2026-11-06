"""对几何高斯噪声图进行参考辅助参数搜索；不修改输出的灰度基底。"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, convolve1d, median_filter as scipy_median
import tifffile

from gauss_filter import gaussian_filter
from median_filter import median_filter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'ex2/out'
REPORT = ROOT / '实验报告'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    noisy = tifffile.imread(ROOT / '实验图片2/gaussian-noise.tif').astype(float)
    clean = tifffile.imread(ROOT / '实验图片2/original_pattern.tif').astype(float)
    # 用离边缘至少12像素的常量区域估计输入的灰度基底。
    flat = np.logical_or.reduce([binary_erosion(clean == v, iterations=12)
                                 for v in [0, 127, 229]])
    gain, offset = np.linalg.lstsq(np.column_stack([clean[flat], np.ones(flat.sum())]),
                                  noisy[flat], rcond=None)[0]
    target = gain * clean + offset
    # 最大核为21，排除11像素外框，避免零填充偏差影响排序；内部边缘保留。
    roi = np.s_[11:-11, 11:-11]
    edge = (~np.logical_or.reduce([binary_erosion(clean == v, iterations=3)
                                   for v in [0, 127, 229]]))
    edge[:11] = False; edge[-11:] = False
    edge[:, :11] = False; edge[:, -11:] = False
    background = binary_erosion(clean == 0, iterations=12)
    rows = []

    def measure(a, method, size, sigma):
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
        residual = a.astype(float) - target
        return {'method': method, 'size': size, 'sigma': float(sigma),
                'aligned_mse': float(np.mean(residual[roi]**2)),
                'edge_rmse': float(np.sqrt(np.mean(residual[edge]**2))),
                'background_std': float(a[background].std()),
                'raw_psnr': float(10*np.log10(255**2/np.mean((a-clean)**2)))}

    def gaussian(size, sigma):
        x = np.arange(size) - size//2
        w = np.exp(-x*x/(2*sigma*sigma)); w /= w.sum()
        return convolve1d(convolve1d(noisy, w, axis=0, mode='constant'),
                          w, axis=1, mode='constant')

    # 10种核尺寸×37种sigma，加上10种中值窗口，共380组。
    for size in range(3, 22, 2):
        for sigma in np.round(np.arange(.4, 4.01, .1), 2):
            rows.append(measure(gaussian(size, sigma), 'gaussian', size, sigma))
    for size in range(3, 22, 2):
        rows.append(measure(scipy_median(noisy, size=size, mode='constant'), 'median', size, 0))
    # 最小参考误差作为主标准。误差在最小值0.1%以内时优先较小核。
    selected = {}
    for method in ['gaussian', 'median']:
        candidates = [r for r in rows if r['method'] == method]
        best = min(r['aligned_mse'] for r in candidates)
        selected[method] = min([r for r in candidates if r['aligned_mse'] <= best*1.001],
                               key=lambda r: (r['size'], r['aligned_mse']))
    result = {'image': 'gaussian-noise', 'candidate_count': len(rows),
              'selection': 'aligned MSE on [11:-11,11:-11]; prefer smaller kernel within 0.1% of minimum',
              'gray_gain': float(gain), 'gray_offset': float(offset),
              'reference_assisted': True, 'selected': selected,
              'baseline': [measure(gaussian(3, 1), 'gaussian', 3, 1),
                           measure(scipy_median(noisy, size=3, mode='constant'), 'median', 3, 0),
                           measure(gaussian(5, 1.5), 'gaussian', 5, 1.5)]}
    (ROOT / 'ex2/tuned_parameters.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'parameter_search.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    g, m = selected['gaussian'], selected['median']
    gaussian_filter(ROOT / '实验图片2/gaussian-noise.tif', OUT / 'gaussian-noise_gaussian_filter.tif',
                    g['size'], g['sigma'])
    median_filter(ROOT / '实验图片2/gaussian-noise.tif', OUT / 'gaussian-noise_median_filter.tif', m['size'])
    # 检查实际自编算法输出与搜索实现一致。
    np.testing.assert_array_equal(tifffile.imread(OUT / 'gaussian-noise_gaussian_filter.tif'),
                                 np.clip(np.rint(gaussian(g['size'], g['sigma'])), 0, 255).astype(np.uint8))
    np.testing.assert_array_equal(tifffile.imread(OUT / 'gaussian-noise_median_filter.tif'),
                                 scipy_median(noisy, size=m['size'], mode='constant').astype(np.uint8))
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei'], 'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout='constrained')
    cases = [(noisy, '噪声输入'), (gaussian(3, 1), '原高斯：3×3，σ=1'),
             (gaussian(g['size'], g['sigma']), f"选定高斯：{g['size']}×{g['size']}，σ={g['sigma']}"),
             (clean, '无噪参考（灰度基底不同）'),
             (scipy_median(noisy, size=3, mode='constant'), '原中值：3×3'),
             (scipy_median(noisy, size=m['size'], mode='constant'), f"选定中值：{m['size']}×{m['size']}")]
    for ax, (a, title) in zip(axes.flat, cases):
        ax.imshow(np.rint(a), cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(title); ax.axis('off')
    fig.savefig(OUT / 'gaussian-noise_tuned_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
