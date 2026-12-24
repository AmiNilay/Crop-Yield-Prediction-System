"""Draw the farm landscape shared by the website and the dashboard.

Writes docs/scene.js (recoloured by season through CSS variables) and
dashboard/scene.svg (default colours).
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rnd = random.Random(7)


def tree(x, y, s, tone="var(--tree,#3f7d55)"):
    return (
        f'<g transform="translate({x} {y}) scale({s})"><path d="M-3 0L-2-30H2L3 0Z" fill="#5b4a36"/>'
        f'<path d="M-30-28C-38-50-20-62-14-62C-10-80 14-82 18-66C34-64 38-42 28-28C14-18-16-18-30-28Z" fill="{tone}"/>'
        '<path d="M6-24C22-30 30-46 18-66C34-64 38-42 28-28C22-24 14-22 6-24Z" fill="#12301f" opacity=".16"/></g>'
    )


def palm(x, y, s, lean):
    fronds = "".join(
        f'<path d="M0 0Q{dx * .5} {dy - 16} {dx} {dy}Q{dx * .45} {dy - 5} 0 0Z"/>'
        for dx, dy in ((-44, 8), (-36, -14), (-14, -28), (16, -28), (38, -12), (44, 10), (-24, 24), (26, 24))
    )
    return (
        f'<g transform="translate({x} {y}) scale({s})"><path d="M-4 0Q{lean * .3}-60 {lean - 2}-120H{lean + 2}Q{lean * .3 + 7}-60 4 0Z" fill="#6b563d"/>'
        f'<g transform="translate({lean} -120)" fill="var(--palm,#2c6b47)">{fronds}</g></g>'
    )


def egret(x, y, s):
    return (
        f'<g transform="translate({x} {y}) scale({s})"><path d="M-3 0V-16M4 0V-16" stroke="#3b3a30" stroke-width="1.6"/>'
        '<path d="M-20-20C-10-34 8-34 14-26C18-34 8-42 14-50C18-55 25-52 24-48L36-46L24-44C18-42 26-32 16-20C8-12-8-14-20-20Z" fill="#fff"/>'
        '<path d="M24-49L36-46L24-45Z" fill="#e59a1c"/></g>'
    )


def bird(x, y, s):
    return f'<path transform="translate({x} {y}) scale({s})" d="M-20-6Q-8-14 0 0Q8-14 20-6Q8-8 0 5Q-8-8-20-6Z" fill="#fff"/>'


grains = "".join(
    f'<ellipse cx="{x}" cy="{y}" rx="3.2" ry="6.5" transform="rotate({r} {x} {y})"/>'
    for x, y, r in ((3, -112, 14), (9, -118, 40), (8, -107, 30), (16, -119, 65), (17, -110, 40), (24, -115, 95), (24, -105, 60), (31, -107, 130), (29, -98, 100), (35, -97, 150))
)
petals = "".join(f'<ellipse cx="0" cy="-13" rx="4.6" ry="10" transform="rotate({a})"/>' for a in range(0, 360, 36))
leaf = "var(--leaf1,#3c8f55)"
plant = (
    '<g id="plant">'
    f'<g style="display:var(--grain,inline)"><path d="M0 4Q-2-60 2-104Q10-124 32-106" fill="none" stroke="{leaf}" stroke-width="3"/>'
    f'<path d="M0 0Q-8-50-34-74Q-14-36 0 0ZM0-10Q10-56 36-66Q14-40 0-10ZM0 0Q-20-30-40-30Q-16-20 0 0Z" fill="{leaf}"/>'
    f'<g fill="var(--grainc,#e9b43a)">{grains}</g></g>'
    f'<g style="display:var(--flower,none)"><path d="M0 4Q3-50 0-96" stroke="{leaf}" stroke-width="4" fill="none"/>'
    f'<path d="M0-24Q-34-30-38-56Q-8-54 0-24ZM0-40Q32-44 38-70Q8-70 0-40Z" fill="{leaf}"/>'
    f'<g transform="translate(0 -102)" fill="#f2b51d">{petals}<circle r="7.5" fill="#6b4220"/></g></g>'
    f'<g style="display:var(--bush,none)" fill="{leaf}" transform="scale(1.45)"><path d="M0 4Q-30-14-46-48Q-10-46 0 4ZM0 4Q30-14 46-48Q10-46 0 4ZM0 4Q-28-40-16-78Q8-46 0 4ZM0 4Q30-40 20-74Q-4-46 0 4Z"/>'
    '<path d="M0 4Q30-40 20-74Q12-34 0 4ZM0 4Q30-14 46-48Q22-22 0 4Z" fill="#12301f" opacity=".14"/></g></g>'
)


def row(y, step, scale, opacity):
    out, x = [], -10
    while x < 1620:
        s = scale * rnd.uniform(0.82, 1.15)
        flip = rnd.choice((1, 1, -1))
        out.append(f'<use href="#plant" transform="translate({x:.0f} {y + rnd.randint(-4, 6)}) rotate({rnd.randint(-5, 5)}) scale({s * flip:.2f} {s:.2f})"/>')
        x += step * rnd.uniform(0.75, 1.25)
    return f'<g opacity="{opacity}">{"".join(out)}</g>'


furrows = "".join(f'<path d="M{700 + i * 26} 322Q{640 + i * 44} 400 {420 + i * 110} 560"/>' for i in range(-9, 14))
cloud = '<path d="M0 0C-8-22 22-34 38-22C48-48 96-46 102-20C124-30 146-14 138 0Z" fill="#fff"/>'

SCENE = f"""<defs>{plant}
<linearGradient id="w" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#d5edf0"/><stop offset="1" stop-color="#9fd0d8"/></linearGradient></defs>
<circle cx="760" cy="120" r="104" fill="var(--sun,#ffd166)" opacity=".28"/><circle cx="760" cy="120" r="66" fill="var(--sun,#ffd166)"/>
<g opacity=".8"><g transform="translate(930 74)">{cloud}</g><g transform="translate(90 40) scale(.8)">{cloud}</g><g transform="translate(1340 50) scale(1.1)">{cloud}</g></g>
{bird(690, 60, .8)}{bird(738, 38, .6)}{bird(652, 34, .5)}{bird(1240, 70, .7)}
<path d="M0 214C140 150 250 158 380 184C510 210 620 160 760 172C920 186 1030 128 1180 160C1330 192 1450 150 1600 180V560H0Z" fill="var(--hill1,#a9cfb9)"/>
<path d="M0 258C180 204 330 236 500 250C700 208 860 232 1010 252C1210 204 1410 222 1600 250V560H0Z" fill="var(--hill2,#7fb592)"/>
{tree(60, 262, .8)}{tree(104, 264, .6)}{tree(420, 268, .7)}{tree(462, 270, .95)}{tree(510, 272, .6)}{tree(1130, 264, .8)}{tree(1180, 262, 1)}{tree(1236, 262, .7)}{tree(1500, 262, .9)}{tree(1556, 262, .7)}
<path d="M0 270C260 252 480 288 760 276C1080 262 1320 248 1600 268V560H0Z" fill="var(--field1,#9ec465)"/>
{palm(672, 292, .95, -14)}{palm(706, 294, .72, 12)}{palm(1016, 282, .9, -16)}
<g transform="translate(790 292)"><path d="M-50 0V-34H46V0Z" fill="#e9d3a8"/><path d="M10 0V-34H46V0Z" fill="#cdb182"/><path d="M-64-30L-34-66H34L60-30Z" fill="#b5643c"/><path d="M34-66L60-30H8L2-66Z" fill="#8f4a2b"/><path d="M-30 0V-22H-14V0Z" fill="#5b4a36"/></g>
<path d="M0 318C300 286 560 326 820 306C1120 284 1380 312 1600 296V560H0Z" fill="var(--field2,#6fae57)"/>
<g fill="none" stroke="var(--field3,#4f9650)" stroke-width="5" opacity=".55">{furrows}</g>
<path d="M0 352C160 330 330 344 470 376C360 420 180 432 0 420Z" fill="url(#w)"/><path d="M1600 330C1420 330 1270 350 1170 384C1290 420 1450 424 1600 408Z" fill="url(#w)"/>
<path d="M0 352C160 330 330 344 470 376" fill="none" stroke="#fff" stroke-width="3" opacity=".6"/>
{egret(250, 398, .8)}{egret(312, 386, .6)}{egret(1330, 384, .75)}{egret(1440, 400, .9)}
<path d="M0 446C320 400 620 470 900 440C1180 410 1400 446 1600 426V560H0Z" fill="var(--field3,#4f9650)"/>
{row(520, 27, .82, .75)}
<path d="M0 506C400 484 800 520 1600 498V560H0Z" fill="var(--field4,#2f7747)"/>
{row(572, 33, 1.02, 1)}"""


def main():
    body = SCENE.replace("\n", "")
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 560" preserveAspectRatio="xMidYMax slice">'
    (ROOT / "dashboard" / "scene.svg").write_text(f"{head}{body}</svg>\n", encoding="utf-8")
    (ROOT / "docs" / "scene.js").write_text(
        "// Generated by scripts/build_scene.py. Do not edit.\n"
        f'document.getElementById("scene").innerHTML={json.dumps(head + body + "</svg>")};\n',
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
