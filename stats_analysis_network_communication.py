import pandas as pd
import numpy as np
from scipy import stats
import itertools

# The metrics and experiments you want to target
TARGET_METRICS = ["Max_Size", "Peak_Round"]

TARGET_METRICS = ["Total_Stubborn_Moves"]

TARGET_EXPERIMENTS = [
    "BA_Local_LLM_50", "BA_None_LLM_50", 
    "ER_Local_LLM_50", "ER_None_LLM_50", 
    "CC_Local_LLM_50", "CC_None_LLM_50", 
    "WS_Local_LLM_50", "WS_None_LLM_50"
]

def run_stats_for_model(df, target_model):
    """Runs the statistical pipeline for a specific model."""
    
    # 1. Filter for ONLY the target model AND the target experiments
    df_filtered = df[
        (df['Model'] == target_model) & 
        (df['Experiment'].isin(TARGET_EXPERIMENTS))
    ].copy()
    
    if df_filtered.empty:
        print(f"Error: No matching data found for Model: {target_model} with the target experiments. Skipping...\n")
        return

    print(f"\nSuccessfully isolated {len(df_filtered)} rows for {target_model}.")

    # Loop through each metric
    for metric in TARGET_METRICS:
        print("\n" + "#"*70)
        print(f"### RUNNING ANALYSIS FOR METRIC: {metric.upper()} ###")
        print("#"*70)

        if metric not in df_filtered.columns:
            print(f"Error: The column '{metric}' was not found in the CSV. Skipping...")
            continue

        # Group data by experiment for the chosen metric
        groups = [group[metric].values for name, group in df_filtered.groupby('Experiment')]
        group_names = list(df_filtered.groupby('Experiment').groups.keys())
        
        print("\n" + "="*50)
        print(f"STEP 1: TESTING ASSUMPTIONS ({metric})")
        print("="*50)

        # --- Assumption 1: Normality (Shapiro-Wilk) ---
        print("--- Normality (Shapiro-Wilk Test) ---")
        all_normal = True
        for name, data in zip(group_names, groups):
            # Drop NaNs just in case some runs are missing data for this metric
            clean_data = data[~pd.isna(data)] 
            if len(clean_data) >= 3:
                stat, p_val = stats.shapiro(clean_data)
                is_normal = p_val > 0.05
                print(f"{name:15}: p={p_val:.4f} -> {'Normal' if is_normal else 'NOT Normal'}")
                if not is_normal:
                    all_normal = False
            else:
                print(f"{name:15}: Not enough data for Shapiro-Wilk.")
                all_normal = False

        # --- Assumption 2: Homogeneity of Variances (Levene's Test) ---
        print("\n--- Equal Variances (Levene's Test) ---")
        clean_groups = [g[~pd.isna(g)] for g in groups]
        levene_stat, levene_p = stats.levene(*clean_groups)
        variances_equal = levene_p > 0.05
        print(f"All Groups combined: p={levene_p:.4f} -> {'Equal Variances' if variances_equal else 'UNEQUAL Variances'}")

        print("\n" + "="*50)
        print(f"STEP 2: MAIN STATISTICAL TEST ({metric})")
        print("="*50)
        
        if all_normal and variances_equal:
            print("Assumptions met! Running parametric One-Way ANOVA...\n")
            stat, p_value = stats.f_oneway(*clean_groups)
            test_name = "ANOVA"
        else:
            print("Assumptions violated (expected for bounded data).")
            print("Running non-parametric Kruskal-Wallis H-test...\n")
            stat, p_value = stats.kruskal(*clean_groups)
            test_name = "Kruskal-Wallis"

        print(f"{test_name} Results:")
        print(f"Test Statistic: {stat:.4f}")
        print(f"P-value: {p_value:.4e}")
        
        if p_value < 0.05:
            print(f"\nCONCLUSION: There IS a statistically significant difference in {metric} across the topologies/conditions (p < 0.05).")
            run_post_hoc(group_names, clean_groups, metric, target_model)
        else:
            print(f"\nCONCLUSION: There is NO statistically significant difference in {metric} across these groups (p >= 0.05).")


def run_post_hoc(group_names, groups, metric_name, target_model):
    """Runs Pairwise Mann-Whitney U tests and outputs a formatted table of significant results."""
    print("\n" + "="*50)
    print(f"STEP 3: TARGETED POST-HOC PAIRWISE COMPARISONS ({metric_name})")
    print("="*50)
    print("Filtering pairs: Comparing only 'Same Topology, Different Communication' OR 'Different Topology, Same Communication'.")

    all_pairs = list(itertools.combinations(range(len(groups)), 2))
    valid_comparisons = []
    
    for i, j in all_pairs:
        name1 = group_names[i]
        name2 = group_names[j]
        
        topo1, comm1 = name1.split('_')[0], name1.split('_')[1]
        topo2, comm2 = name2.split('_')[0], name2.split('_')[1]
        
        same_topo = (topo1 == topo2)
        same_comm = (comm1 == comm2)
        
        if same_topo ^ same_comm: 
            valid_comparisons.append((i, j))

    alpha = 0.05
    corrected_alpha = alpha / len(valid_comparisons) 
    print(f"Running {len(valid_comparisons)} meaningful comparisons.")
    print(f"Bonferroni Adjusted Threshold: p < {corrected_alpha:.4e}\n")
    
    # Store results in a list of dictionaries to easily convert to a DataFrame
    table_data = []
    
    for i, j in valid_comparisons:
        stat, p_val = stats.mannwhitneyu(groups[i], groups[j], alternative='two-sided')
        
        if p_val < corrected_alpha:
            # Calculate the means for context
            mean1 = np.mean(groups[i])
            mean2 = np.mean(groups[j])
            
            table_data.append({
                'Group 1': group_names[i],
                'Group 2': group_names[j],
                f'Mean 1': mean1,
                f'Mean 2': mean2,
                'U-Statistic': stat,
                'P-Value': p_val
            })
            
    if table_data:
        print(f"Found {len(table_data)} significant differences:\n")
        
        # Convert to DataFrame and sort by the most significant P-values
        results_df = pd.DataFrame(table_data)
        results_df = results_df.sort_values(by='P-Value', ascending=True).reset_index(drop=True)
        
        # Format the numbers for cleaner terminal printing
        format_dict = {
            'Mean 1': lambda x: f"{x:.2f}",
            'Mean 2': lambda x: f"{x:.2f}",
            'U-Statistic': lambda x: f"{x:.1f}",
            'P-Value': lambda x: f"{x:.4e}"
        }
        
        # Print the formatted table
        print(results_df.to_string(formatters=format_dict, index=False, justify='left'))
        
        # Save this specific table to a CSV using the target_model to keep filenames distinct
        filename = f"Significant_Differences_network_communication_{target_model}_{metric_name}.csv"
        results_df.to_csv(filename, index=False)
        print(f"\nTable saved to {filename}")
        
    else:
        print("No targeted pairwise differences survived the Bonferroni correction.")


def main(csv_path="Master_Cross_Model_Behavior_Results.csv"):
    print(f"Loading data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find '{csv_path}'. Make sure it's in the same directory.")
        return

    # Extract all unique models from the CSV
    unique_models = df['Model'].dropna().unique()
    
    print(f"Found {len(unique_models)} unique models to process: {', '.join(unique_models)}\n")
    
    # Loop through each model
    for model in unique_models:
        print("\n\n" + "*"*80)
        print(f"*** BEGINNING ANALYSIS FOR MODEL: {model} ***")
        print("*"*80)
        
        run_stats_for_model(df, model)

if __name__ == "__main__":
    main()