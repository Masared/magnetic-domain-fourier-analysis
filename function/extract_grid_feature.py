import numpy as np
import matplotlib.pyplot as plt

def extract_grid_feature(power_spectrum, grid_size=(8, 8)):
    """
    2Dパワースペクトルを格子状に分割し、各グリッドの平均パワーを特徴量として抽出する関数。

    Args:
        power_spectrum (np.ndarray): 2Dのパワースペクトル画像。
        grid_size (tuple): 画像を分割するグリッドのサイズ (行数, 列数)。
                           デフォルトは (8, 8)。

    Returns:
        np.ndarray: 各グリッドの平均パワーを並べた1次元の特徴量ベクトル。
                    ベクトルの長さは grid_size[0] * grid_size[1] となる。
    """
    # 画像のサイズを取得
    img_height, img_width = power_spectrum.shape
    # グリッドの行数と列数を取得
    grid_rows, grid_cols = grid_size
    
    # 特徴量を格納するための空のリストを準備
    features = np.zeros(grid_size)
    
    # 各グリッドの高と幅を計算
    # // は小数点以下を切り捨てる除算
    cell_height = img_height // grid_rows
    cell_width = img_width // grid_cols
    
    # グリッド状にループ処理
    for i in range(grid_rows):
        for j in range(grid_cols):
            # 現在のグリッドの領域（スライス）を定義
            start_y = i * cell_height
            end_y = start_y + cell_height
            start_x = j * cell_width
            end_x = start_x + cell_width
            
            # 画像から現在のグリッド領域を切り出す
            grid_cell = power_spectrum[start_y:end_y, start_x:end_x]
            
            # そのグリッド領域の平均値を計算し、リストに追加
            mean_power = np.mean(grid_cell)
            features[i, j] = mean_power
            
    # リストをNumPy配列に変換して返す
    return features
if __name__ == '__main__':
    # サンプルとして、模擬的な「空間画像」を作成
    y, x = np.indices((256, 256))
    center_y, center_x = 128, 128
    radius = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    spatial_image = np.exp(-((radius - 30)**2) / 10) + np.exp(-((radius - 60)**2) / 10)
    spatial_image += np.sin(x/5) * np.cos(y/10)
    
    # --- FFTを実行してパワースペクトルを計算 ---
    f_transform = np.fft.fft2(spatial_image)
    f_shift = np.fft.fftshift(f_transform)
    mag = np.abs(f_shift)**2
    
    # --- グリッド特徴量の計算 ---
    GRID_SIZE = (8, 8)
    
    # 変更した関数を呼び出す
    features_2d_grid = extract_grid_feature(mag, grid_size=GRID_SIZE)
    
    print("--- グリッド特徴量（2次元配列） ---")
    # print(features_2d_grid)
    print(f"\n特徴量配列の形状: {features_2d_grid.shape}")


    # --- 結果をプロットして確認 ---
    plt.figure(figsize=(12, 6))
    
    # 1. 元のパワースペクトル画像
    plt.subplot(1, 2, 1)
    plt.imshow(mag, cmap='viridis') 
    plt.title('Power Spectrum (`mag`)')
    
    # グリッドの境界線を描画
    img_height, img_width = mag.shape
    cell_height = img_height / GRID_SIZE[0]
    cell_width = img_width / GRID_SIZE[1]
    for i in range(1, GRID_SIZE[0]):
        plt.axhline(i * cell_height - 0.5, color='r', linestyle='--')
    for j in range(1, GRID_SIZE[1]):
        plt.axvline(j * cell_width - 0.5, color='r', linestyle='--')

    # 2. 抽出した特徴量をグリッド状に可視化
    # ★ 変更点: reshapeが不要になり、直接2次元配列を渡すだけでよくなった
    plt.subplot(1, 2, 2)
    plt.imshow(features_2d_grid, cmap='viridis', interpolation='nearest')
    plt.title(f'Grid Features ({GRID_SIZE[0]}x{GRID_SIZE[1]})')
    plt.xlabel('Grid Column')
    plt.ylabel('Grid Row')
    
    plt.tight_layout()
    plt.show()
