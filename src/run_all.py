"""
分析パイプライン マスタースクリプト

全分析を正しい順序で実行する。
現時点ではスケルトン（枠組みのみ）。各ステップの実装に応じて更新する。
"""


def main():
    print("=" * 60)
    print("ACEs・うつ病歴・予防医療行動 分析パイプライン")
    print("=" * 60)

    # ステップ1: データ検証
    print("\n[Step 1] データ検証")
    from src.validate_data import run_all_checks
    run_all_checks()

    # ステップ2: データ前処理
    print("\n[Step 2] データ前処理")
    from src.preprocess import run_preprocessing
    run_preprocessing()

    # ステップ3: EDA（変数ごとの記録。アウトカムは1変数ずつの分布と欠損のみ）
    print("\n[Step 3] EDA")
    from src.eda import main as run_eda
    run_eda()

    # ステップ3b: 記述統計
    print("\n[Step 3b] 記述統計")
    print("  → 未実装")

    # ステップ4・5: 主解析・下位スコアの副解析・副次的な解析・感度分析1〜8（設計シート9-2）
    # 本物のアウトカムを使う。結果と表は outputs/results/
    print("\n[Step 4-5] 確認的解析・副次的な解析・感度分析")
    from src.run_analysis import main as run_analysis
    run_analysis()

    print("\n" + "=" * 60)
    print("パイプライン完了")
    print("=" * 60)


if __name__ == "__main__":
    main()
