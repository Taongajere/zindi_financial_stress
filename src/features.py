import pandas as pd

MONTHS = [1, 2, 3, 4, 5, 6]          # m1 = most recent, m6 = oldest
INFLOWS = ["received", "deposit", "transfer_from_bank"]
OUTFLOWS = ["withdraw", "mm_send", "paybill", "merchantpay"]


def add_features(df):
    new = {}

    # 1. Monthly money in, money out, and net
    for m in MONTHS:
        inflow = sum(df[f"m{m}_{c}_total_value"] for c in INFLOWS)
        outflow = sum(df[f"m{m}_{c}_total_value"] for c in OUTFLOWS)
        new[f"m{m}_inflow"] = inflow
        new[f"m{m}_outflow"] = outflow
        new[f"m{m}_net_flow"] = inflow - outflow

    new = pd.DataFrame(new, index=df.index)
    df = pd.concat([df, new], axis=1)

    # 2. Summaries across the 6 months
    stats = {}
    for name in ["inflow", "outflow", "net_flow", "daily_avg_bal"]:
        cols = [f"m{m}_{name}" for m in MONTHS]
        old = [f"m{m}_{name}" for m in [4, 5, 6]]

        stats[f"{name}_mean"] = df[cols].mean(axis=1)
        stats[f"{name}_std"] = df[cols].std(axis=1)
        stats[f"{name}_trend"] = df[f"m1_{name}"] - df[old].mean(axis=1)

    # 3. Spending ratio (+1 avoids dividing by zero)
    stats["spend_ratio_m1"] = df["m1_outflow"] / (df["m1_inflow"] + 1)
    stats["spend_ratio_6m"] = (
        df[[f"m{m}_outflow" for m in MONTHS]].sum(axis=1)
        / (df[[f"m{m}_inflow" for m in MONTHS]].sum(axis=1) + 1)
    )

    return pd.concat([df, pd.DataFrame(stats, index=df.index)], axis=1)