import re
import time

def extract_xy(path):
    """Extracts X and Y Tile numbers from path."""
    m = re.search(r'X(\d+)_Y(\d+)', path)
    if m:
        return int(m.group(1)), int(m.group(2))
    else:
        return float('inf'), float('inf')  # falls kein Match


def format_time(seconds):
    """Format the time in hours, minutes, and seconds."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"

