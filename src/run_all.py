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

    # ステップ4: 確認的解析（主解析）
    print("\n[Step 4] 確認的解析")
    print("  → 未実装")
    # 4a: サーベイロジスティック回帰と標準化による Δ(a)・IC（アウトカムごと）
    # 4b: 下位スコア（虐待・家庭の機能不全）の副解析

    # ステップ5: 副次的な解析と感度分析（設計シート9-2）
    print("\n[Step 5] 副次的な解析・感度分析")
    print("  → 未実装")

    print("\n" + "=" * 60)
    print("パイプライン完了")
    print("=" * 60)


if __name__ == "__main__":
    main()
