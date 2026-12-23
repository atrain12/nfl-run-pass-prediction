# %% Imports

import re
from html import escape


# %% Team Badge

def team_badge(team, team_info, size=75):

    color = str(
        team_info.get("team_color", "#243952")
    )

    # Validate background color
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):

        color = "#243952"

    # Calculate background brightness
    r = int(color[1:3], 16)
    g = int(color[3:5], 16)
    b = int(color[5:7], 16)

    brightness = (
        0.299 * r +
        0.587 * g +
        0.114 * b
    )

    # Ensure readable text
    text_color = (
        "#111111" if brightness > 150
        else "#FFFFFF"
    )

    return f"""
    <div class="team-badge" style="
        background-color: {color};
        color: {text_color};
        width: {size}px;
        height: {size}px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: Arial, sans-serif;
        font-weight: 800;
        font-size: {int(size * 0.30)}px;
        flex-shrink: 0;
        box-sizing: border-box;
    ">
        {escape(str(team))}
    </div>
    """