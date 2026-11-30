-- Reserve room for short result tables and their captions in the PDF.
-- The report has no genuinely multi-page tables. Estimate wrapped lines from
-- cell lengths so a footer caption is not stranded on the following page.
function Table(tbl)
  if not FORMAT:match("latex") then
    return nil
  end
  local columns = math.max(#tbl.colspecs, 1)
  local characters_per_line = math.max(90 / columns, 12)
  local lines = 0
  local function count_rows(rows)
    for _, row in ipairs(rows) do
      local row_lines = 1
      for _, cell in ipairs(row.cells) do
        local text = pandoc.utils.stringify(cell.contents)
        row_lines = math.max(row_lines, math.ceil(#text / characters_per_line))
      end
      lines = lines + row_lines
    end
  end
  count_rows(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do
    count_rows(body.head)
    count_rows(body.body)
  end
  count_rows(tbl.foot.rows)
  local points = math.min(535, 70 + 12 * lines)
  return {pandoc.RawBlock("latex", "\\Needspace{" .. points .. "pt}"), tbl}
end

