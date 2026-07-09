from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from nba_api.stats.endpoints import leaguegamelog
import warnings

warnings.filterwarnings(action='ignore', category=UserWarning, module='sklearn')

# Load the dataset
year = '2025-26'
games = leaguegamelog.LeagueGameLog(
    season=year,
    season_type_all_star='Regular Season'
)

df = games.get_data_frames()[0]

# Display available columns
print("Available columns:")
print(df.columns.tolist())
print("\nDataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# ============ FEATURE ENGINEERING ============

# Define target variable (e.g., Win = 1, Loss = 0)
df['TARGET'] = (df['WL'] == 'W').astype(int)

# Select numerical features relevant for prediction
# Common NBA features that predict wins:
feature_columns = [
    'FG_PCT',      # Field Goal Percentage
    'FT_PCT',      # Free Throw Percentage
    'FG3_PCT',     # 3-Point Percentage
    'REB',         # Rebounds
    'AST',         # Assists
    'TOV',         # Turnovers
    'STL',         # Steals
    'BLK',         # Blocks
    'PF',          # Personal Fouls
    'PLUS_MINUS'   # Point Differential
]

# ============ FEATURE SELECTION ============

# Remove rows with missing values
df_clean = df[feature_columns + ['TARGET']].dropna()

# Check correlations with target
correlations = df_clean.corr()['TARGET'].sort_values(ascending=False)
print("\nFeature Correlation with Win (TARGET):")
print(correlations)

# Keep features with correlation > 0.1 (or adjust threshold)
selected_features = correlations[abs(correlations) > 0.1].index.tolist()
selected_features.remove('TARGET')

print(f"\nSelected {len(selected_features)} features: {selected_features}")

# ============ DATA PREPARATION ============

X = df_clean[selected_features]
y = df_clean['TARGET']

# Standardize features (important for logistic regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ============ TRAIN LOGISTIC REGRESSION ============

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# ============ EVALUATE MODEL ============

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

print(f"\nModel Performance:")
print(f"Training Accuracy: {train_score:.4f}")
print(f"Testing Accuracy: {test_score:.4f}")
print(f"ROC-AUC Score: {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, model.predict(X_test)))

# ============ FEATURE IMPORTANCE ============

feature_importance = pd.DataFrame({
    'Feature': selected_features,
    'Coefficient': model.coef_[0]
}).sort_values('Coefficient', key=abs, ascending=False)

print("\nFeature Importance (Coefficients):")
print(feature_importance)

# ============ PLAYOFF SIMULATION ============

from nba_api.stats.endpoints import leaguestandings

# Load team standings for playoff seeding
standings = leaguestandings.LeagueStandings(season='2025-26')
standings_df = standings.get_data_frames()[0]

print("\nStandings columns:", standings_df.columns.tolist())

# Get team stats aggregated by TEAM_ID and TEAM_ABBREVIATION so we can join with standings
team_stats = (
    df.groupby(['TEAM_ID', 'TEAM_ABBREVIATION'])[selected_features]
    .mean()
    .reset_index()
)

# Compute win percentage per TEAM_ID (fallback to 0 if no games)
wins = df[df['TARGET'] == 1].groupby('TEAM_ID').size()
games_played = df.groupby('TEAM_ID').size()
team_stats['WIN_PCT'] = team_stats['TEAM_ID'].map((wins / games_played).to_dict()).fillna(0)

# Index by TEAM_ID for easy lookup when joining with standings
team_stats = team_stats.set_index('TEAM_ID')

east_teams = standings_df[standings_df['Conference'] == 'East'].head(8)
west_teams = standings_df[standings_df['Conference'] == 'West'].head(8)
east_teams_ids = east_teams['TeamID'].tolist()
west_teams_ids = west_teams['TeamID'].tolist()

# Convert top-8 team IDs to team abbreviations using the aggregated team_stats table
id_to_abbr = team_stats['TEAM_ABBREVIATION'].to_dict()

east_teams = [id_to_abbr.get(team_id) for team_id in east_teams_ids if id_to_abbr.get(team_id)]
west_teams = [id_to_abbr.get(team_id) for team_id in west_teams_ids if id_to_abbr.get(team_id)]

print("\nConverted East team IDs to abbreviations:", east_teams)
print("Converted West team IDs to abbreviations:", west_teams)

print("\n" + "="*60)
print("TEAM STATS (Averaged)")
print("="*60)
print(team_stats.head(10))

# ============ FUNCTION: PREDICT GAME WINNER ============

def predict_game_winner(team1, team2, scaler, model):
    """
    Predict winner between two teams using logistic regression.
    Returns: team1 win probability
    """
    try:
        # team_stats is indexed by TEAM_ID; we simulate using abbreviations, so find rows
        team1_row = team_stats[team_stats['TEAM_ABBREVIATION'] == team1]
        team2_row = team_stats[team_stats['TEAM_ABBREVIATION'] == team2]
        if team1_row.empty or team2_row.empty:
            raise KeyError('Team not found in team_stats')

        # Get team features
        team1_stats = team1_row[selected_features].values.reshape(1, -1)
        team2_stats = team2_row[selected_features].values.reshape(1, -1)

        # Scale features
        team1_scaled = scaler.transform(team1_stats)
        team2_scaled = scaler.transform(team2_stats)

        # Get win probability for team1 (higher is better)
        team1_prob = model.predict_proba(team1_scaled)[0][1]
        team2_prob = model.predict_proba(team2_scaled)[0][1]

        # Normalize probabilities
        total = team1_prob + team2_prob
        team1_win_prob = team1_prob / total if total > 0 else 0.5

        return team1_win_prob
    except Exception:
        # If team not in data, use win percentage as fallback (match by abbreviation)
        try:
            team1_wp = team_stats[team_stats['TEAM_ABBREVIATION'] == team1]['WIN_PCT'].mean()
            team2_wp = team_stats[team_stats['TEAM_ABBREVIATION'] == team2]['WIN_PCT'].mean()
            if np.isnan(team1_wp) or np.isnan(team2_wp) or (team1_wp + team2_wp) == 0:
                return 0.5
            return team1_wp / (team1_wp + team2_wp)
        except:
            return 0.5

# ============ FUNCTION: SIMULATE SERIES ============

def simulate_series(team1, team2, scaler, model, best_of=7):
    """
    Simulate a best-of series between two teams (default best-of-7).
    Returns: winning team name
    """
    wins_needed = (best_of // 2) + 1
    team1_wins = 0
    team2_wins = 0
    
    for game in range(best_of):
        win_prob = predict_game_winner(team1, team2, scaler, model)
        if np.random.random() < win_prob:
            team1_wins += 1
        else:
            team2_wins += 1
        
        # Exit early if series is decided
        if team1_wins == wins_needed:
            return team1
        if team2_wins == wins_needed:
            return team2
    
    return team1 if team1_wins > team2_wins else team2

# ============ FUNCTION: SIMULATE PLAYOFF BRACKET ============

def simulate_playoff_bracket(east_teams, west_teams, scaler, model):
    """
    Simulate entire playoff bracket (East and West conferences).
    Expects `east_teams` and `west_teams` to be lists of 8 team abbreviations.
    Returns: Championship winner
    """
    # First Round (standard seeding: 1v8, 4v5, 2v7, 3v6)
    east_round1 = [
        simulate_series(east_teams[0], east_teams[7], scaler, model),
        simulate_series(east_teams[3], east_teams[4], scaler, model),
        simulate_series(east_teams[2], east_teams[5], scaler, model),
        simulate_series(east_teams[1], east_teams[6], scaler, model),
    ]

    west_round1 = [
        simulate_series(west_teams[0], west_teams[7], scaler, model),
        simulate_series(west_teams[3], west_teams[4], scaler, model),
        simulate_series(west_teams[2], west_teams[5], scaler, model),
        simulate_series(west_teams[1], west_teams[6], scaler, model),
    ]
    
    # Conference Semifinals
    east_round2 = [
        simulate_series(east_round1[0], east_round1[1], scaler, model),
        simulate_series(east_round1[2], east_round1[3], scaler, model),
    ]
    
    west_round2 = [
        simulate_series(west_round1[0], west_round1[1], scaler, model),
        simulate_series(west_round1[2], west_round1[3], scaler, model),
    ]
    
    # Conference Finals
    east_champ = simulate_series(east_round2[0], east_round2[1], scaler, model)
    west_champ = simulate_series(west_round2[0], west_round2[1], scaler, model)
    
    # NBA Finals
    champion = simulate_series(east_champ, west_champ, scaler, model)
    
    return champion

# ============ RUN PLAYOFF SIMULATIONS ============

print("\n" + "="*60)
print("PLAYOFF SIMULATION - 10,000 ITERATIONS")
print("="*60)

# Use the top-8 lists computed from standings earlier: `east_teams` and `west_teams`
print(f"\nSimulating with East: {east_teams}\n           West: {west_teams}\n")

championship_winners = {}
num_simulations = 10000

np.random.seed(42)
for i in range(num_simulations):
    if (i + 1) % 1000 == 0:
        print(f"Completed {i + 1}/{num_simulations} simulations...")
    
    champion = simulate_playoff_bracket(east_teams, west_teams, scaler, model)
    championship_winners[champion] = championship_winners.get(champion, 0) + 1

# ============ DISPLAY CHAMPIONSHIP PREDICTIONS ============

results = pd.DataFrame({
    'Team': list(championship_winners.keys()),
    'Championships': list(championship_winners.values()),
    'Probability': [v/num_simulations * 100 for v in championship_winners.values()]
}).sort_values('Championships', ascending=False)

print("\n" + "="*60)
print("CHAMPIONSHIP PREDICTIONS")
print("="*60)
print(results.to_string(index=False))

# ============ VISUALIZE PREDICTIONS ============

plt.figure(figsize=(12, 6))
results_sorted = results.sort_values('Probability', ascending=True)
plt.barh(results_sorted['Team'], results_sorted['Probability'], color='steelblue')
plt.xlabel('Championship Probability (%)', fontsize=12)
plt.ylabel('Team', fontsize=12)
plt.title(f'{year} NBA Championship Win Probability (10,000 Simulations)', fontsize=14)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('championship_predictions.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'championship_predictions.png'")
plt.show()
