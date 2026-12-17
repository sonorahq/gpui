#!/usr/bin/env python3
"""Generate GpuiTestColrV1.ttf: two COLRv1 color glyphs with no COLRv0 layers.

"A" fills the upper half of its clip box with a gradient from red on the left
to blue on the right, so tests can check its orientation and placement. "B"
fills its clip box with a sweep from red at 180 degrees to blue at 360, counter
-clockwise around the centre, so the lower half sweeps and the upper half pads.

Run from this directory: `python3 make_test_colrv1_font.py`.
"""

from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib.tables.otTables import PaintFormat

UPEM = 1000
OUT = "GpuiTestColrV1.ttf"


def glyph(contours=()):
    pen = TTGlyphPen(None)
    for contour in contours:
        pen.moveTo(contour[0])
        for point in contour[1:]:
            pen.lineTo(point)
        pen.closePath()
    return pen.glyph()


def main():
    builder = FontBuilder(UPEM, isTTF=True)
    builder.setupGlyphOrder([".notdef", "A", "upper", "B", "full"])
    builder.setupCharacterMap({0x41: "A", 0x42: "B"})
    builder.setupGlyf(
        {
            ".notdef": glyph(),
            "A": glyph(),
            "upper": glyph([[(0, 300), (0, 800), (1000, 800), (1000, 300)]]),
            "B": glyph(),
            "full": glyph([[(0, -200), (0, 800), (1000, 800), (1000, -200)]]),
        }
    )
    builder.setupHorizontalMetrics(
        {
            ".notdef": (500, 0),
            "A": (1000, 0),
            "upper": (1000, 0),
            "B": (1000, 0),
            "full": (1000, 0),
        }
    )
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable(
        {
            "familyName": "GpuiTestColrV1",
            "styleName": "Regular",
            "uniqueFontIdentifier": "GpuiTestColrV1-Regular",
            "fullName": "GpuiTestColrV1",
            "psName": "GpuiTestColrV1-Regular",
            "version": "Version 1.0",
        }
    )
    builder.setupOS2(
        sTypoAscender=800,
        sTypoDescender=-200,
        usWinAscent=800,
        usWinDescent=200,
    )
    builder.setupPost()

    builder.font["CPAL"] = buildCPAL([[(1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)]])
    gradient = {
        "Format": PaintFormat.PaintLinearGradient,
        "ColorLine": {
            "ColorStop": [
                {"StopOffset": 0.0, "PaletteIndex": 0, "Alpha": 1.0},
                {"StopOffset": 1.0, "PaletteIndex": 1, "Alpha": 1.0},
            ]
        },
        "x0": 0,
        "y0": 0,
        "x1": 1000,
        "y1": 0,
        "x2": 0,
        "y2": 1000,
    }
    sweep = {
        "Format": PaintFormat.PaintSweepGradient,
        "ColorLine": gradient["ColorLine"],
        "centerX": 500,
        "centerY": 300,
        "startAngle": 180,
        "endAngle": 360,
    }
    builder.font["COLR"] = buildCOLR(
        {
            "A": {
                "Format": PaintFormat.PaintGlyph,
                "Paint": gradient,
                "Glyph": "upper",
            },
            "B": {
                "Format": PaintFormat.PaintGlyph,
                "Paint": sweep,
                "Glyph": "full",
            },
        },
        version=1,
        clipBoxes={"A": (0, -200, 1000, 800), "B": (0, -200, 1000, 800)},
    )
    builder.save(OUT)


if __name__ == "__main__":
    main()
