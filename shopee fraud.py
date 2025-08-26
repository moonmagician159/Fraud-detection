import pandas as pd
import numpy as np

#1. Load and Clean Data-------------------------------------------------------------
try:
    # Load all data files
    raw_data = pd.read_excel('shopee raw data.xlsx', sheet_name= 'raw data')
    buyer_mapping = pd.read_excel('shopee raw data.xlsx', sheet_name= 'mapping table buyer')
    seller_mapping = pd.read_excel('shopee raw data.xlsx', sheet_name= 'mapping table seller')

    # Clean column names by stripping whitespace
    raw_data.columns = raw_data.columns.str.strip()
    buyer_mapping.columns = buyer_mapping.columns.str.strip()
    seller_mapping.columns = seller_mapping.columns.str.strip()

    # Merge into a single master DataFrame
    df = pd.merge(raw_data, buyer_mapping, on='buyer_id', how='left')
    df = pd.merge(df, seller_mapping, on='seller_id', how='left')

    # Prepare data for analysis
    df.rename(columns={'gmv_usd': 'transaction_amount', 'order_create_time': 'timestamp'}, inplace=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['buyer_commercial_group'].fillna('Unknown', inplace=True)
    df['seller_type'].fillna('Unknown', inplace=True)
    df['voucher_amt_usd'] = pd.to_numeric(df['voucher_amt_usd'], errors='coerce').fillna(0)

except FileNotFoundError as e:
    print(f"Error: A data file was not found. Please check the file path. Details: {e}")
    exit()


#2. Define Scoring System and Dynamic Thresholds-------------------------------------------------------------
# Define weights for each fraud rule
SCORE_WEIGHTS = {
    'Blacklisted Item': 50,
    'Card Testing Pattern': 40,
    'Collusion (Anomalous Loyalty)': 35,
    'Voucher Hard Limit Exceeded': 30,
    'Ships to Hotspot Address': 30,
    'Anomalous Value': 25,
    'Rapid Identical Txn': 25,
    'High Frequency Buyer': 20,
    'Anomalous Buyer-Seller Velocity': 20,
    'High Cancellation Rate': 15,
    'Multiple Addresses': 15,
    'High Voucher Value': 10,
    'Unusual Off-Hours Activity': 10,
    'High Item Quantity': 10,
    'Multiple Payment Methods': 10,
    'High-Value Risky Payment': 5,
    'High Voucher Ratio': 5,
    'High Voucher Velocity': 5
}

# Calculate dynamic thresholds
high_value_thresh = df['transaction_amount'].quantile(0.95)
low_value_thresh = df['transaction_amount'].quantile(0.10)
buyer_hourly_counts = df.groupby(['buyer_id', df['timestamp'].dt.floor('H')]).size().reset_index(name='txn_count')
hourly_txn_threshold = buyer_hourly_counts['txn_count'].quantile(0.999)
buyer_address_counts = df.groupby('buyer_id')['buyer_shipping_address'].nunique()
address_threshold = buyer_address_counts.quantile(0.99)
buyer_payment_method_counts = df.groupby('buyer_id')['payment_method'].nunique()
payment_method_threshold = buyer_payment_method_counts.quantile(0.99)
item_quantity_in_order = df.groupby(['order_id', 'item_id']).size()
quantity_threshold = item_quantity_in_order.quantile(0.99)
daily_interaction_counts = df.groupby([df['timestamp'].dt.date, 'buyer_id', 'seller_id']).size()
interaction_threshold = daily_interaction_counts.quantile(0.999)

#3. Set up rules of redflags -------------------------------------------------------------
df = df.sort_values(by='timestamp').reset_index(drop=True)
df['suspicion_score'] = 0
df['suspicion_reason'] = ''

def add_suspicion(indices, reason): #add scores and reasons
    score = SCORE_WEIGHTS.get(reason, 0)
    valid_indices = df.index.intersection(indices)
    if not valid_indices.empty:
        df.loc[valid_indices, 'suspicion_score'] += score
        df.loc[valid_indices, 'suspicion_reason'] = df.loc[valid_indices, 'suspicion_reason'] + reason + ' | '

# Technique 1: Anomalous Transaction Value
mean_amount = df['transaction_amount'].mean()
std_amount = df['transaction_amount'].std()
if std_amount > 0:
    df['amount_zscore'] = np.abs((df['transaction_amount'] - mean_amount) / std_amount)
    add_suspicion(df[df['amount_zscore'] > 3].index, 'Anomalous Value')

df['date_hour'] = df['timestamp'].dt.floor('h') 
suspicious_buyers_freq = buyer_hourly_counts[buyer_hourly_counts['txn_count'] > hourly_txn_threshold]
for _, row in suspicious_buyers_freq.iterrows():
    row_date_hour = pd.to_datetime(row['timestamp']).floor('h')
    add_suspicion(df[(df['buyer_id'] == row['buyer_id']) & (df['date_hour'] == row_date_hour)].index, 'High Frequency Buyer')

# Technique 3: Rapid Identical Transactions
df_sorted_time = df.sort_values(by=['buyer_id', 'seller_id', 'transaction_amount', 'timestamp'])
time_diffs = df_sorted_time.groupby(['buyer_id', 'seller_id', 'transaction_amount'])['timestamp'].diff().dt.total_seconds()
add_suspicion(time_diffs[time_diffs <= 120].index, 'Rapid Identical Txn')

# Technique 4: High Cancellation Rate
buyer_order_counts = df.groupby('buyer_id').size()
buyer_cancelled_counts = df[df['order_status'] == 'CANCELLED'].groupby('buyer_id').size()
cancellation_rate = (buyer_cancelled_counts / buyer_order_counts).fillna(0)
suspicious_cancellers = cancellation_rate[(cancellation_rate > 0.9) & (buyer_order_counts >= 5)].index
add_suspicion(df[df['buyer_id'].isin(suspicious_cancellers)].index, 'High Cancellation Rate')

# Technique 5: Multiple Shipping Addresses
buyers_with_many_addresses = buyer_address_counts[buyer_address_counts > address_threshold].index
add_suspicion(df[df['buyer_id'].isin(buyers_with_many_addresses)].index, 'Multiple Addresses')

# Technique 6: Suspicious Voucher Usage
df['voucher_ratio'] = df['voucher_amt_usd'] / df['transaction_amount']
mean_voucher = df['voucher_amt_usd'].mean()
std_voucher = df['voucher_amt_usd'].std()
if std_voucher > 0:
    df['voucher_zscore'] = np.abs((df['voucher_amt_usd'] - mean_voucher) / std_voucher)
    add_suspicion(df[df['voucher_zscore'] > 3].index, 'High Voucher Value')
add_suspicion(df[df['voucher_ratio'] > 0.8].index, 'High Voucher Ratio')

# Technique 7: High-Value Risky Payment Method
add_suspicion(df[(df['payment_method'] == 'PAY_COD') & (df['transaction_amount'] > high_value_thresh)].index, 'High-Value Risky Payment')

# Technique 8: Anomalous Buyer-Seller Velocity
daily_dates = df['timestamp'].dt.date.rename('date')
daily_interaction_counts = df.groupby([daily_dates, 'buyer_id', 'seller_id']).size()
high_velocity_pairs = daily_interaction_counts[daily_interaction_counts > interaction_threshold].reset_index()
high_velocity_pairs = high_velocity_pairs.rename(columns={0: 'interaction_count'})

if not high_velocity_pairs.empty:
    merged = pd.merge(df.assign(date=df['timestamp'].dt.date), high_velocity_pairs, on=['date', 'buyer_id', 'seller_id'], how='inner')
    add_suspicion(merged.index, 'Anomalous Buyer-Seller Velocity')

# Technique 9: Multiple Payment Methods
buyers_with_many_methods = buyer_payment_method_counts[buyer_payment_method_counts > payment_method_threshold].index
add_suspicion(df[df['buyer_id'].isin(buyers_with_many_methods)].index, 'Multiple Payment Methods')

# Technique 10: High Quantity of a Single Item in an Order
high_quantity_orders = item_quantity_in_order[item_quantity_in_order > quantity_threshold].reset_index()
high_quantity_orders = high_quantity_orders.rename(columns={0: 'quantity'})
if not high_quantity_orders.empty:
    merged_qty = pd.merge(df, high_quantity_orders, on=['order_id', 'item_id'], how='inner')
    add_suspicion(merged_qty.index, 'High Item Quantity')

# Technique 11: Card Testing Pattern
df_sorted_seq = df.sort_values(by=['buyer_id', 'timestamp'])
df_sorted_seq['prev_status'] = df_sorted_seq.groupby('buyer_id')['order_status'].shift(1)
df_sorted_seq['prev_amount'] = df_sorted_seq.groupby('buyer_id')['transaction_amount'].shift(1)
card_testing_indices = df_sorted_seq[(df_sorted_seq['prev_status'] == 'CANCELLED') & (df_sorted_seq['prev_amount'] > high_value_thresh) & (df_sorted_seq['transaction_amount'] < low_value_thresh)].index
add_suspicion(card_testing_indices, 'Card Testing Pattern')

# Technique 12: Collusion Pattern (Anomalous Loyalty)
total_spend_per_buyer = df.groupby('buyer_id')['transaction_amount'].sum()
spend_per_buyer_seller = df.groupby(['buyer_id', 'seller_id'])['transaction_amount'].sum()
top_seller_spend = spend_per_buyer_seller.groupby('buyer_id').max()
loyalty_ratio = (top_seller_spend / total_spend_per_buyer).fillna(0)
suspiciously_loyal_buyers = loyalty_ratio[(loyalty_ratio > 0.98) & (buyer_order_counts >= 10)].index
add_suspicion(df[df['buyer_id'].isin(suspiciously_loyal_buyers)].index, 'Collusion (Anomalous Loyalty)')

# Technique 13: Geospatial Hotspotting
prelim_suspicious_buyers = df[df['suspicion_score'] > 20]['buyer_id'].unique()
address_buyer_counts = df[df['buyer_id'].isin(prelim_suspicious_buyers)].groupby('buyer_shipping_address')['buyer_id'].nunique()
hotspot_addresses = address_buyer_counts[address_buyer_counts > 1].index
add_suspicion(df[df['buyer_shipping_address'].isin(hotspot_addresses)].index, 'Ships to Hotspot Address')

# Technique 14: Off-Hours Activity
df['hour'] = df['timestamp'].dt.hour
off_hours = [2, 3, 4, 5]
buyer_off_hours_txns = df[df['hour'].isin(off_hours)].groupby('buyer_id').size()
off_hour_ratio = (buyer_off_hours_txns / buyer_order_counts).fillna(0)
off_hours_buyers = off_hour_ratio[(off_hour_ratio > 0.5) & (buyer_order_counts >= 5)].index
add_suspicion(df[df['buyer_id'].isin(off_hours_buyers)].index, 'Unusual Off-Hours Activity')

# Technique 15: Voucher Velocity
voucher_velocity = df.groupby(['buyer_id', 'date_hour'])['voucher_code'].nunique().reset_index(name='unique_vouchers')
high_velocity_voucher_users = voucher_velocity[voucher_velocity['unique_vouchers'] > 5]
if not high_velocity_voucher_users.empty:
    merged_voucher = pd.merge(df, high_velocity_voucher_users, on=['buyer_id', 'date_hour'], how='inner')
    add_suspicion(merged_voucher.index, 'High Voucher Velocity')

# Technique 16: Dynamic Blacklisting
high_risk_transactions = df[df['suspicion_score'] > 50]
toxic_item_counts = high_risk_transactions['item_id'].value_counts()
BLACKLISTED_ITEMS = set(toxic_item_counts[toxic_item_counts >= 3].index)
if BLACKLISTED_ITEMS:
    print(f"Dynamically identified {len(BLACKLISTED_ITEMS)} items for the blacklist.")
    add_suspicion(df[df['item_id'].isin(BLACKLISTED_ITEMS)].index, 'Blacklisted Item')
else:
    print("No items met the criteria for dynamic blacklisting.")
    
# Technique 17: Static Hard Limit on Vouchers
VOUCHER_HARD_LIMIT = 500
add_suspicion(df[df['voucher_amt_usd'] > VOUCHER_HARD_LIMIT].index, 'Voucher Hard Limit Exceeded')


# 4. Final analysis and output-------------------------------------------------------------
suspicious_transactions = df[df['suspicion_score'] > 0].copy()
suspicious_transactions['suspicion_reason'] = suspicious_transactions['suspicion_reason'].str.strip().str.rstrip('| ')
suspicious_transactions = suspicious_transactions.sort_values(by='suspicion_score', ascending=False)

# Save all suspicious transactions to a CSV file
suspicious_transactions.to_csv('final_full_suspicious_report.csv', index=False)
print("Full report of all suspicious transactions saved to 'final_full_suspicious_report.csv'")

# Display a summary breakdown of risk levels
print("\n--- Breakdown of Transactions by Suspicion Score ---")
score_bins = [0, 10, 25, 50, 75, 100, 1000]
score_labels = ['1-10 (Very Low)', '11-25 (Low)', '26-50 (Medium)', '51-75 (High)', '76-100 (Very High)', '>100 (Critical)']
if not suspicious_transactions.empty:
    suspicious_transactions['score_bracket'] = pd.cut(suspicious_transactions['suspicion_score'], bins=score_bins, labels=score_labels)
    print(suspicious_transactions['score_bracket'].value_counts().sort_index())
else:
    print("No transactions were flagged by the system.")


# Save high-risk transactions to another CSV file for manual review
HIGH_RISK_THRESHOLD = 75
high_risk_cases = suspicious_transactions[suspicious_transactions['suspicion_score'] > HIGH_RISK_THRESHOLD]

if not high_risk_cases.empty:
    high_risk_cases.to_csv('high_risk_cases_for_review.csv', index=False)
    print(f"Successfully exported {len(high_risk_cases)} high-risk cases (score > {HIGH_RISK_THRESHOLD}) to 'high_risk_cases_for_review.csv'")
else:
    print(f"No transactions found with a suspicion score greater than {HIGH_RISK_THRESHOLD}.")

# Calculate the total value of ALL suspicious transactions
total_suspicious_volume = suspicious_transactions['transaction_amount'].sum()
print(f"The total value of all {len(suspicious_transactions)} suspicious transactions is: ${total_suspicious_volume:,.2f}")

# Calculate the total value of ONLY the high-risk transactions for review
high_risk_volume = high_risk_cases['transaction_amount'].sum()
print(f"The total value of the {len(high_risk_cases)} most critical high-risk cases (score > 75) is: ${high_risk_volume:,.2f}")