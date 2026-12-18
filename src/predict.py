import numpy as np
import joblib
import pandas as pd
from preprocess import cation_smiles, anion_smiles
from preprocess import compute_descriptors
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SCALER_PKL =MODELS_DIR / "scaler.pkl"
VAR_MASK_NPY = MODELS_DIR / "var_mask.npy"
NAN_COLS_MASK = MODELS_DIR / "nan_cols_mask.npy"
VS_MODELS_PKL = MODELS_DIR / "vs_models.pkl"


# ========== 构建筛选池 ==========
# 阳离子简称映射
cation_short = {
    'C4MIm or BMIM': 'BMIM',
    'EMIM or C2MIm': 'EMIM',
    'C2OHMIM': 'C2OHMIM',
    'C6MIm or HMIM': 'HMIM',
    'C8MIm': 'C8MIm',
    'MEDAH (CH2OH)2CH3NH': 'MEDAH',
    'DMEAH (N11H,CH2OH)': 'DMEAH',
}
# 阴离子简称映射
anion_short = {
    'BF4': 'BF4', 'PF6': 'PF6', 'TFSI or NTf2': 'TFSI',
    'TfO OR TFMS': 'TfO', 'OAc or CH3COO': 'OAc',
    'CH3CH2CO2': 'CH3CH2CO2', 'L-lactate': 'L-lactate',
    '(C2F5)3PF3 or TPTP': 'TPTP', 'HCO2': 'HCO2',
    'EtSO4': 'EtSO4', 'MeSO4': 'MeSO4',
}

def main():
    # 创建目录
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("=== 虚拟筛选：全组合扫描 ===")
    print("=" * 80)

    # ========== 加载预处理对象 ==========
    scaler = joblib.load(SCALER_PKL)
    var_mask = np.load(VAR_MASK_NPY)
    nan_cols = np.load(NAN_COLS_MASK)
    df = pd.read_csv(DATA_DIR / "zhao_data.csv")
    vs_models = joblib.load(VS_MODELS_PKL)

    # 加载 LOIO 全局评价结果
    loio_global_results = pd.read_csv(
        OUTPUTS_DIR / "loio_cv_model_comparison.csv"
    ).to_dict(orient="records")

    # 加载四个模型逐 IL 的评价结果
    loio_fold_results = {}

    for name in ["XGBoost", "RF", "SVR", "GPR"]:
        loio_fold_results[name] = pd.read_csv(
            OUTPUTS_DIR / f"loio_cv_{name}_per_il.csv"
        )

    train_cations = list(cation_smiles.keys())   # 7
    train_anions = list(anion_smiles.keys())      # 11
    measured_pairs = set()

    for _, row in df[['Cation', 'Anion']].drop_duplicates().iterrows():
        #整行去除
        measured_pairs.add((row['Cation'], row['Anion']))

    # Tier 1: 已知离子新组合（7x11 - 26 = 51）
    tier1_pool = []
    for cat in train_cations:
        for ani in train_anions:
            if (cat, ani) not in measured_pairs:
                tier1_pool.append((cat, ani, 1))

    # Tier 2-4: 新阴离子（TFA/SCN/DCN）x 已知阳离子 = 21
    new_anion_smiles = {
        'TFA': '[O-]C(=O)C(F)(F)F',
        'SCN': '[S-]C#N',
        'DCN': 'N#C[N-]C#N',
    }
    # TFA: 羧酸根家族（类似 OAc, L-lactate, CH3CH2CO2）-> Tier 2
    # SCN: 拟卤素，仅与 TFSI/TfO 共享 S 原子 -> Tier 3
    # DCN: 二氰胺，训练集无氰基阴离子 -> Tier 4
    new_anion_tier = {'TFA': 2, 'SCN': 3, 'DCN': 4}
    tier234_pool = []
    for ani_name, ani_smi in new_anion_smiles.items():
        for cat in train_cations:
            tier234_pool.append((cat, ani_name, new_anion_tier[ani_name]))

    all_pool = tier1_pool + tier234_pool  # 51 + 21 = 72
    print(f"筛选池: {len(tier1_pool)} Tier 1 (已知离子新组合) + {len(tier234_pool)} Tier 2-4 (新阴离子) = {len(all_pool)} ILs")

    # 合并所有 SMILES 字典
    all_cation_smiles = cation_smiles
    all_anion_smiles = {**anion_smiles, **new_anion_smiles}
    # 扩展阴离子简称映射
    anion_short.update({'TFA': 'TFA', 'SCN': 'SCN', 'DCN': 'DCN'})

    # ==========  计算描述符 ==========
    cation_desc = compute_descriptors(all_cation_smiles)
    anion_desc = compute_descriptors(all_anion_smiles)

    # ========== 批量预测 ==========
    tier_labels = {1: "保守外推", 2: "类似物支持", 3: "较高风险", 4: "高风险"}
    tier_explanations = {
        1: "训练集内离子的新组合（保守外推）",
        2: "新阴离子TFA，含明确结构类似物（羧酸根家族：OAc、L-lactate、CH3CH2CO2）",
        3: "新阴离子SCN，化学类似物有限",
        4: "新阴离子DCN，无已知类似物（高风险外推）",
    }

    all_vs_results = {}
    for T_cond, P_cond in [(303.15, 1.0), (313.15, 1.0)]:
        results = []
        for cat, ani, tier in all_pool:
            il_short = f"[{cation_short[cat]}][{anion_short[ani]}]"
            row = {"IL": il_short, "Tier": tier, "Cation_long": cat, "Anion_long": ani}
            cat_vec = cation_desc.loc[cat].values
            ani_vec = anion_desc.loc[ani].values
            feat = np.concatenate([cat_vec, ani_vec, [T_cond, P_cond]])
            feat = np.nan_to_num(feat, nan=0.0)
            feat = feat[~nan_cols]
            feat = feat[var_mask]
            feat_s = scaler.transform(feat.reshape(1, -1))
            preds = []

            for m_name in ["XGBoost", "RF", "SVR", "GPR"]:
                p = vs_models[m_name].predict(feat_s)[0]
                row[m_name] = round(p, 4)
                preds.append(p)
            row["Mean"] = round(np.mean(preds), 4)
            row["Std"] = round(np.std(preds), 4)
            row["Range"] = round(max(preds) - min(preds), 4)
            results.append(row)

        vs_df = pd.DataFrame(results)
        vs_df = vs_df.sort_values("Mean", ascending=False)

        # --- 输出：Top 20 ---
        print(f"\n{'─'*105}")
        print(f"  Top 20 (按四模型均值排序)")
        print(f"{'─'*105}")
        print(f"{'Rank':<5} {'IL':<22} {'Tier':<6} {'XGBoost':>8} {'RF':>8} {'SVR':>8} {'GPR':>8} {'Mean':>8} {'Std':>8} {'Range':>8}")
        print(f"{'─'*105}")
        for i, (_, r) in enumerate(vs_df.head(20).iterrows(), 1):
            print(f"{i:<5} {r['IL']:<22} {tier_labels[r['Tier']]:<6} {r['XGBoost']:>8.4f} {r['RF']:>8.4f} {r['SVR']:>8.4f} {r['GPR']:>8.4f} {r['Mean']:>8.4f} {r['Std']:>8.4f} {r['Range']:>8.4f}")

        # --- 分级统计 ---
        print(f"\n--- 分级统计 ---")
        for tier in [1, 2, 3, 4]:
            tier_df = vs_df[vs_df["Tier"] == tier]
            n = len(tier_df)
            if n == 0:
                continue
            top3 = tier_df.head(3)
            top3_str = ", ".join(f"{r['IL']}({r['Mean']:.4f})" for _, r in top3.iterrows())
            n_small = (tier_df["Range"] <= 0.05).sum()
            n_moderate = ((tier_df["Range"] > 0.05) & (tier_df["Range"] <= 0.15)).sum()
            n_large = (tier_df["Range"] > 0.15).sum()
            print(f"  Tier {tier}（{tier_labels[tier]}）: {n} ILs")
            print(f"    依据: {tier_explanations[tier]}")
            print(f"    Mean范围: [{tier_df['Mean'].min():.4f}, {tier_df['Mean'].max():.4f}], "
                  f"Range中位数: {tier_df['Range'].median():.4f}")
            print(f"    Range分级: ≤0.05 小分歧 {n_small} / 0.05–0.15 中等分歧 {n_moderate} / >0.15 大分歧 {n_large}")
            print(f"    Top 3: {top3_str}")

        vs_df.to_csv(OUTPUTS_DIR / f'virtual_screening_full_{int(T_cond)}K.csv', index=False, encoding='utf-8-sig')
        print(f"\n已保存: virtual_screening_full_{int(T_cond)}K.csv ({len(vs_df)} ILs)")
        all_vs_results[T_cond] = vs_df

    # ========== 候选推荐（Tier–Range–LOIO 顺序条件，Table 6/7）==========
    print("\n" + "=" * 60)
    print("=== 候选推荐（Tier–Range–LOIO，顺序条件）===")
    print("=" * 60)
    print("""
    决策规则（顺序条件，非加权打分）:
      1. Tier     —— 化学空间分级（阴离子优先、阳离子次之）
      2. Range    —— Δx≤0.05 小分歧 / 0.05<Δx≤0.15 中等分歧 / Δx>0.15 大分歧
      3. LOIO回测 —— 参考 IL 逐IL R²（≥0.8 强证据 / 0~0.8 有限 / <0 历史失败 / 无参考 证据不足）
    结论: Tier1 + Range小 + 强参考证据 → 推荐；
          Tier2 + Range≤中等 + 正向参考 → 次级推荐；
          参考 R²<0 → 即使预测溶解度高也降级；Range大或无参考 → 不直接推荐。
    """)

    vs303 = all_vs_results[303.15]

    print("--- 满足 Tier + Range 两个自动判据的候选（进入人工 LOIO 回测）---")
    t1_small = vs303[(vs303["Tier"] == 1) & (vs303["Range"] <= 0.05)].sort_values("Mean", ascending=False)
    print(f"  Tier 1 且 Range≤0.05: {len(t1_small)} 个")
    for _, r in t1_small.iterrows():
        print(f"    {r['IL']:<22} Range={r['Range']:.4f}  Mean={r['Mean']:.4f}")
    t2_moderate = vs303[(vs303["Tier"] == 2) & (vs303["Range"] <= 0.15)].sort_values("Mean", ascending=False)
    print(f"  Tier 2 且 Range≤0.15: {len(t2_moderate)} 个")
    for _, r in t2_moderate.iterrows():
        print(f"    {r['IL']:<22} Range={r['Range']:.4f}  Mean={r['Mean']:.4f}")

    print("""
    --- LOIO-CV 回测---
    回测需为候选指定化学结构最相似的参考 IL（阴离子、阳离子），
    参考 IL 的逐 IL R2 直接读取自 outputs/loio_cv_XGBoost_per_il.csv（evaluate.py 生成），
    """)

    il_id_by_pair = {
        (row["Cation"], row["Anion"]): row["IL_ID"]
        for _, row in df[["Cation", "Anion", "IL_ID"]].drop_duplicates().iterrows()
    }
    xgb_r2 = loio_fold_results["XGBoost"].set_index("IL_ID")["R2"]

    def ref_r2(cation, anion):
        il_id = il_id_by_pair.get((cation, anion))
        return None if il_id is None else xgb_r2.get(il_id)

    # (候选, [(参考阳离子, 参考阴离子), ...], 论文Table7结论)
    representative = [
        ("[HMIM][L-lactate]", [("EMIM or C2MIm", "L-lactate")], "推荐"),
        ("[BMIM][L-lactate]", [("EMIM or C2MIm", "L-lactate")], "推荐"),
        ("[HMIM][CH3CH2CO2]", [("EMIM or C2MIm", "CH3CH2CO2")], "降级（参考R²<0，需验证）"),
        ("[BMIM][TFA]", [("EMIM or C2MIm", "OAc or CH3COO"),
                         ("EMIM or C2MIm", "L-lactate")], "次级推荐"),
        ("[HMIM][DCN]", [], "不推荐（Tier4、Range大、无参考类似物）"),
    ]
    print(f"  {'候选':<22} {'参考IL':<32} {'参考R²':>10}  结论")
    for cand, refs, verdict in representative:
        if not refs:
            print(f"  {cand:<22} {'—':<32} {'—':>10}  {verdict}")
            continue
        ref_names = " / ".join(f"[{cation_short[rc]}][{anion_short[ra]}]" for rc, ra in refs)
        r2_vals = [ref_r2(rc, ra) for rc, ra in refs]
        r2_str = "-".join(f"{v:.2f}" if v is not None else "—" for v in r2_vals)
        print(f"  {cand:<22} {ref_names:<32} {r2_str:>10}  {verdict}")

    # ========== 主模型推荐==========
    print("\n" + "="*60)
    print("=== 主模型推荐===")

    # 逐IL汇总指标
    per_il_stats = {}
    for name, fold_df in loio_fold_results.items():
        valid = fold_df[fold_df['R2'].notna()]
        per_il_stats[name] = {
            "R2_gt_0_8_frac": (valid['R2'] > 0.8).sum() / len(fold_df),
            "IL_RMSE_median": fold_df['RMSE'].median(),
        }

    # 评分权重: LOIO R² (35%) + MAE倒数 (25%) + R²>0.8占比 (25%) + IL_RMSE中位数倒数 (15%)
    mae_inv = {r["model"]: 1.0 / r["MAE"] for r in loio_global_results}
    rmse_med_inv = {name: 1.0 / per_il_stats[name]["IL_RMSE_median"] for name in per_il_stats}
    mae_inv_max = max(mae_inv.values())
    rmse_med_inv_max = max(rmse_med_inv.values())
    r2_max = max(r["R2"] for r in loio_global_results)
    frac_max = max(per_il_stats[name]["R2_gt_0_8_frac"] for name in per_il_stats)

    scores = {}
    for r in loio_global_results:
        name = r["model"]
        s = (0.35 * (r["R2"] / r2_max) +
             0.25 * (mae_inv[name] / mae_inv_max) +
             0.25 * (per_il_stats[name]["R2_gt_0_8_frac"] / frac_max) +
             0.15 * (rmse_med_inv[name] / rmse_med_inv_max))
        scores[name] = s

    ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    print("\n综合排序:")
    for i, (name, s) in enumerate(ranking, 1):
        r = next(row for row in loio_global_results if row["model"] == name)
        print(f"  {i}. {name}: score={s:.4f}  (LOIO R²={r['R2']:.4f}, MAE={r['MAE']:.4f}, "
              f"R²>0.8={per_il_stats[name]['R2_gt_0_8_frac']:.1%}, "
              f"IL RMSE med={per_il_stats[name]['IL_RMSE_median']:.4f})")

    print(f"\n推荐主模型: {ranking[0][0]}")
    print("="*60)

if __name__ == "__main__":
    main()