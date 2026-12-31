"""Regenerate the A4 PDF beside this script with the rig extra and ReportLab."""

from io import BytesIO
from pathlib import Path

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from pdse.utils.geometry.rig_calibration import BOARD_SIZE, board_png


def write_target(path):
    page = landscape(A4)
    width, height = (n * 35 * mm for n in BOARD_SIZE)
    left, bottom = (page[0] - width) / 2, (page[1] - height) / 2
    pdf = Canvas(str(path), pagesize=page, invariant=True)
    pdf.setTitle("3D-PDSE | ChArUco 7 x 5 | 35 mm")
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(left, page[1] - 11 * mm, "3D-PDSE    /    ChArUco    7 x 5")
    pdf.setFont("Helvetica", 9)
    pdf.drawRightString(page[0] - left, page[1] - 11 * mm, "DICT_4X4_50     /     Square 35 mm     /     Marker 26.25 mm")
    pdf.drawImage(ImageReader(BytesIO(board_png())), left, bottom, width, height)
    pdf.drawString(left, 9 * mm, "Print at 100% on A4. Keep the white border. Mount flat and measure the printed square size.")
    pdf.drawRightString(page[0] - left, 9 * mm, "Target   245 x 175 mm")
    pdf.save()


if __name__ == "__main__":
    write_target(Path(__file__).resolve().with_name("charuco-7x5-35mm.pdf"))
