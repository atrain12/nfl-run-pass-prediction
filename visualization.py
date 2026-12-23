import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse


def draw_football_field(
    yardline_100,
    ydstogo,
    posteam,
    defteam,
    offense_color="#243952",
    defense_color="#243952"
):

    fig, ax = plt.subplots(figsize=(12, 5.5))

    fig.patch.set_facecolor("#101720")

    # Playing field
    ax.add_patch(Rectangle(
        (0, 0), 120, 53.33,
        facecolor="#287344",
        edgecolor="white"
    ))

        # End zones

    ax.add_patch(Rectangle(
        (0, 0), 10, 53.33,
        facecolor=offense_color
    ))

    ax.add_patch(Rectangle(
        (110, 0), 10, 53.33,
        facecolor=defense_color
    ))

    # Offensive team label

    ax.text(
        5, 26.67, posteam,
        color="white",
        fontsize=20,
        fontweight="bold",
        rotation=90,
        ha="center",
        va="center"
    )

    # Defensive team label

    ax.text(
        115, 26.67, defteam,
        color="white",
        fontsize=20,
        fontweight="bold",
        rotation=-90,
        ha="center",
        va="center"
    )

    # Yard lines
    for yard in range(10, 111, 5):

        ax.plot(
            [yard, yard],
            [0, 53.33],
            color="white",
            linewidth=1,
            alpha=0.6
        )

    # Yard numbers
    for yard in range(20, 110, 10):

        number = min(yard - 10, 110 - yard)

        for y in [5, 48]:

            ax.text(
                yard, y, str(number),
                color="white",
                fontsize=10,
                ha="center",
                va="center"
            )

    # NFL hash marks
    for yard in range(11, 110):

        for y in [23.58, 29.75]:

            ax.plot(
                [yard, yard],
                [y - 0.6, y + 0.6],
                color="white",
                linewidth=0.6,
                alpha=0.7
            )

    # Determine field positions
    line_of_scrimmage = 110 - yardline_100

    first_down_marker = min(
        line_of_scrimmage + ydstogo,
        110
    )

    # Line of scrimmage
    ax.axvline(
        line_of_scrimmage,
        color="#52aaff",
        linewidth=3,
        label="Line of Scrimmage"
    )

    # First down marker
    ax.axvline(
        first_down_marker,
        color="#ffe047",
        linewidth=3,
        label="First Down Marker"
    )

    # Football
    football = Ellipse(
        (line_of_scrimmage, 26.67),
        width=2.5,
        height=1.5,
        facecolor="#8B4513",
        edgecolor="white",
        linewidth=1.2,
        zorder=5
    )

    ax.add_patch(football)

    ax.set_xlim(0, 120)
    ax.set_ylim(0, 53.33)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        facecolor="#101720",
        labelcolor="white",
        frameon=False
    )

    fig.tight_layout()

    return fig