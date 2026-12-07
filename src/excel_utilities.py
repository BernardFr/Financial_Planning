from copy import copy

from openpyxl.styles import Border
from openpyxl.styles import PatternFill
from openpyxl.styles import Side
from custom_logger import custom_logger as logger

THIN_GRID_BORDER = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)
#: Room for the cell padding and the autofilter arrow, in characters.
COLUMN_WIDTH_PADDING = 2
PERCENT_MARKER = "%"
THOUSANDS_MARKER = ","
DECIMAL_MARKER = "."
DIGIT_PLACEHOLDER = "0"
PERCENT_PER_UNIT = 100

HEADER_BORDER = Border(
    left=Side(style="medium"),
    right=Side(style="medium"),
    top=Side(style="medium"),
    bottom=Side(style="medium"),
)

def _bold(font):
    """Copy of ``font`` with bold set (openpyxl styles are immutable in place)."""
    bold_font = copy(font)
    bold_font.bold = True
    return bold_font


def format_worksheet(worksheet) -> None:
    """
    Formats the worksheet with bold headers, number formatting, and column widths.
    """
    # Bold first row and first column - freeze first row and first column
    for cell in worksheet[1]:
        cell.font = _bold(cell.font)
    for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row, min_col=1, max_col=1):
        for cell in row:
            cell.font = _bold(cell.font)
    worksheet.freeze_panes = worksheet["B2"]

    # display float numbers with 2 decimal places and thousands separator
    for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row, min_col=1, max_col=worksheet.max_column):
        for cell in row:
            if isinstance(cell.value, float):
                cell.number_format = "#,##0.00"
# Format column widths to fit the content
    for column_cells in worksheet.columns:
        max_length = 0
        column = column_cells[0].column_letter  # Get the column name
        for cell in column_cells:
            try:  # Necessary to avoid error on empty cells
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            except Exception as e:
                logger.warning(f"Error calculating max length for column {column}: {e}")
        adjusted_width = (max_length + 2)
        worksheet.column_dimensions[column].width = adjusted_width
    # Apply a grid to the entire worksheet
    for row in worksheet.iter_rows(min_row=1, max_row=worksheet.max_row, min_col=1, max_col=worksheet.max_column):
        for cell in row:
            cell.border = HEADER_BORDER if cell.row == 1 else THIN_GRID_BORDER
    return None


def autofit_columns(worksheet) -> None:
    """
    Set each column's width to fit its longest cell as displayed: a number as its ``number_format`` shows it
    (decimals, thousands separator, percent), rather than with all its digits.
    """
    for column_cells in worksheet.columns:
        width = max((len(_displayed_text(cell)) for cell in column_cells), default=0)
        worksheet.column_dimensions[column_cells[0].column_letter].width = width + COLUMN_WIDTH_PADDING


def _displayed_text(cell) -> str:
    """
    ``cell``'s value as Excel shows it, close enough to size its column: numbers per the decimals, thousands
    separator and percent sign of its ``number_format``; other values as text; blank as "".
    """
    value = cell.value
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    number_format = cell.number_format
    is_percent = PERCENT_MARKER in number_format
    _, _, after_point = number_format.partition(DECIMAL_MARKER)
    decimals = len(after_point) - len(after_point.lstrip(DIGIT_PLACEHOLDER))
    thousands = THOUSANDS_MARKER if THOUSANDS_MARKER in number_format else ""
    shown = value * PERCENT_PER_UNIT if is_percent else value
    return f"{shown:{thousands}.{decimals}f}" + (PERCENT_MARKER if is_percent else "")
