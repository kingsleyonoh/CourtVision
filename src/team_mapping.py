"""
NBA Team Mapping
Maps team abbreviations to full team names.
"""

NBA_TEAMS = {
    # Eastern Conference - Atlantic
    'BOS': 'Boston Celtics',
    'BKN': 'Brooklyn Nets',
    'NYK': 'New York Knicks',
    'PHI': 'Philadelphia 76ers',
    'TOR': 'Toronto Raptors',
    
    # Eastern Conference - Central
    'CHI': 'Chicago Bulls',
    'CLE': 'Cleveland Cavaliers',
    'DET': 'Detroit Pistons',
    'IND': 'Indiana Pacers',
    'MIL': 'Milwaukee Bucks',
    
    # Eastern Conference - Southeast
    'ATL': 'Atlanta Hawks',
    'CHA': 'Charlotte Hornets',
    'MIA': 'Miami Heat',
    'ORL': 'Orlando Magic',
    'WAS': 'Washington Wizards',
    
    # Western Conference - Northwest
    'DEN': 'Denver Nuggets',
    'MIN': 'Minnesota Timberwolves',
    'OKC': 'Oklahoma City Thunder',
    'POR': 'Portland Trail Blazers',
    'UTA': 'Utah Jazz',
    
    # Western Conference - Pacific
    'GSW': 'Golden State Warriors',
    'LAC': 'Los Angeles Clippers',
    'LAL': 'Los Angeles Lakers',
    'PHX': 'Phoenix Suns',
    'SAC': 'Sacramento Kings',
    
    # Western Conference - Southwest
    'DAL': 'Dallas Mavericks',
    'HOU': 'Houston Rockets',
    'MEM': 'Memphis Grizzlies',
    'NOP': 'New Orleans Pelicans',
    'SAS': 'San Antonio Spurs'
}

def get_full_team_name(abbr):
    """
    Convert team abbreviation to full team name.
    
    Args:
        abbr: Team abbreviation (e.g., 'LAL', 'BOS')
        
    Returns:
        str: Full team name or abbreviation if not found
    """
    return NBA_TEAMS.get(abbr, abbr)

def get_team_abbr(full_name):
    """
    Convert full team name to abbreviation.
    
    Args:
        full_name: Full team name (e.g., 'Los Angeles Lakers')
        
    Returns:
        str: Team abbreviation (e.g., 'LAL') or None if not found
    """
    # Create reverse mapping
    # This could be cached but for now simple iteration is fine
    for abbr, name in NBA_TEAMS.items():
        if name.lower() == full_name.lower():
            return abbr
    return None
