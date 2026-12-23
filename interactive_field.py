import streamlit as st


football_field = st.components.v2.component(

    "interactive_football_field",

    html="""
        <canvas id="field" width="1200" height="540"></canvas>
        <div id="position"></div>
    """,

    css="""
        canvas {
        width: 90%;
        height: auto;
        aspect-ratio: 3.2 / 1;
        margin: 0 auto;
        border-radius: 8px;
        cursor: grab;
        touch-action: none;
        display: block;
    }

        canvas:active {
            cursor: grabbing;
        }

        #position {
            text-align: center;
            padding: 10px;
            color: var(--st-text-color);
            font-weight: 600;
        }
    """,

    js="""
    export default function(component) {

        const {
            parentElement,
            data,
            setTriggerValue
        } = component;

        const canvas = parentElement.querySelector("#field");
        const label = parentElement.querySelector("#position");
        const ctx = canvas.getContext("2d");

        let yardline = data.yardline;
        let dragging = false;

        function draw() {

            ctx.clearRect(0, 0, 1200, 540);

            // Field
            ctx.fillStyle = "#287344";
            ctx.fillRect(0, 0, 1200, 540);

            // Offensive end zone
            ctx.fillStyle = data.offense_color || "#243952";
            ctx.fillRect(0, 0, 100, 540);

            // Defensive end zone
            ctx.fillStyle = data.defense_color || "#243952";
            ctx.fillRect(1100, 0, 100, 540);

            // Yard lines
            ctx.strokeStyle = "rgba(255,255,255,0.65)";
            ctx.lineWidth = 2;

            for (let x = 100; x <= 1100; x += 50) {
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x, 540);
                ctx.stroke();
            }

            // Yard numbers
            ctx.fillStyle = "white";
            ctx.font = "22px Arial";
            ctx.textAlign = "center";

            for (let x = 200; x < 1100; x += 100) {

                const number = Math.min(
                    (x - 100) / 10,
                    (1100 - x) / 10
                );

                ctx.fillText(number, x, 35);
                ctx.fillText(number, x, 520);
            }

            // NFL hash marks
            ctx.lineWidth = 1.5;

            for (let x = 110; x < 1100; x += 10) {

                for (const y of [239, 301]) {

                    ctx.beginPath();
                    ctx.moveTo(x, y - 5);
                    ctx.lineTo(x, y + 5);
                    ctx.stroke();
                }
            }

            // Team names
            ctx.fillStyle = "white";
            ctx.font = "bold 28px Arial";

            ctx.fillText(data.posteam, 50, 280);
            ctx.fillText(data.defteam, 1150, 280);

            // Field position
            const los = 1100 - yardline * 10;

            const firstDown = Math.min(
                los + data.ydstogo * 10,
                1100
            );

            // Line of scrimmage
            ctx.strokeStyle = "#52aaff";
            ctx.lineWidth = 5;

            ctx.beginPath();
            ctx.moveTo(los, 0);
            ctx.lineTo(los, 540);
            ctx.stroke();

            // First down marker
            ctx.strokeStyle = "#ffe047";

            ctx.beginPath();
            ctx.moveTo(firstDown, 0);
            ctx.lineTo(firstDown, 540);
            ctx.stroke();

            // Football
            ctx.beginPath();

            ctx.ellipse(
                los, 270,
                15, 9,
                0, 0, Math.PI * 2
            );

            ctx.fillStyle = "#8B4513";
            ctx.fill();

            ctx.strokeStyle = "white";
            ctx.lineWidth = 2;
            ctx.stroke();

            // Football laces
            ctx.beginPath();
            ctx.moveTo(los - 7, 270);
            ctx.lineTo(los + 7, 270);
            ctx.stroke();

            // Field position label
            if (yardline === 50) {

                label.textContent = "Midfield";

            } else if (yardline > 50) {

                label.textContent =
                    "OWN " + (100 - yardline);

            } else {

                label.textContent =
                    "OPP " + yardline;
            }
        }

        function updatePosition(event) {

            const rect = canvas.getBoundingClientRect();

            const x =
                (event.clientX - rect.left)
                * canvas.width / rect.width;

            yardline = Math.round(
                (1100 - x) / 10
            );

            yardline = Math.max(
                1, Math.min(99, yardline)
            );

            draw();
        }

        // Start dragging
        canvas.onpointerdown = (event) => {

            dragging = true;

            canvas.setPointerCapture(event.pointerId);

            updatePosition(event);
        };

        // Move football
        canvas.onpointermove = (event) => {

            if (dragging) {
                updatePosition(event);
            }
        };

        // Send final position to Python
        canvas.onpointerup = (event) => {

            if (!dragging) return;

            dragging = false;

            updatePosition(event);

            setTriggerValue("move", yardline);
        };

        canvas.onpointercancel = () => {
            dragging = false;
            yardline = data.yardline;
            draw();
        };

        draw();
    }
    """
)