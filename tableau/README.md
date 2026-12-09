# tableau/

This folder is for the project's Tableau dashboard, which is being built.

- The Tableau workbook will be saved here. It is kept in git.
- `tableau/data/` holds the CSV files the workbook reads. Code writes them from the project's saved results, so they are not kept in git.

## The look

The dashboard is 1366 by 768. Titles are in Georgia, and everything else is in Tableau's own font. Cards are white on a pale grey page, with corners rounded by 8. There are 20 pixels at the edges of the page and 16 between cards.

## Colours

Every colour in the workbook comes from these tables. The four player colours are the ones in the chart of the main README.

| Player | Strong: lines, bars and selling hours | Pale: buying hours |
| --- | --- | --- |
| Perfect foresight | `#666666` | `#c9c9c9` |
| My model | `#257de0` | `#a8cbf3` |
| Textbook method | `#f47230` | `#fbc7ac` |
| Same as last week | `#00b894` | `#99e3d4` |

| Source of power, from the foot of the stack up | Colour |
| --- | --- |
| Coal | `#4a4a4a` |
| Gas | `#8c8c8c` |
| Wind onshore | `#257de0` |
| Wind offshore | `#a8cbf3` |
| Nuclear | `#0f4a96` |
| Biomass | `#00b894` |
| Waste | `#99e3d4` |
| Solar | `#f47230` |
| Other | `#d4d4d4` |

Five of the source colours are also player colours. The sources are drawn only on the Market tab, where no player is drawn, so there a colour names a source.

| Everything else | Colour |
| --- | --- |
| Page | `#f3f4f6` |
| Card | `#ffffff` |
| Text | `#191919` |
| Small text | `#666666` |
| Gridlines | `#e5e5e5` |
| A button that is selected | `#191919`, with white text |
| The outline of a button that is not | `#d4d4d4` |
| The price lines on the Market tab | `#0e3d7e` |
| The month so far on the Market tab | `#9fb1cb` |
| The same weekday a year earlier, dashed | `#666666` |
| The same weekday ten years earlier, dashed | `#a6a6a6` |
| Weather line | `#555555` |
| Fill under the weather line | `#e6e6e6` |
| An idle hour in a battery plan | `#efefef` |