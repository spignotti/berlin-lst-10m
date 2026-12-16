# input_channels

**Question.** Which candidate input channels carry the same information as another one?

**Data.** Image channels on 20 tiles of 1.6 km (512 000 pixels) for 8 of the 73 overpasses 2017 to 2023, weather channels as one value per overpass for all 73.

**Criterion** (`decisions/README.md`). Of two channels with a Pearson correlation of at least 0.95 in magnitude only one is kept.

**Outcome: candidates.**

| candidate | against | correlation | |
|---|---|---|---|
| Building height, maximum | building height | 0.98 | redundant |
| Building height, standard deviation | building height | 0.32 | not redundant |
| Vegetation height, maximum | vegetation height | 0.89 | not redundant |
| Mean radiation of 72 h | radiation at the overpass | 0.77 | not redundant |
| Vapour pressure deficit | air temperature | 0.88 | not redundant |
| Precipitation of the three 24 h windows | sum of 72 h | 0.55 to 0.73 | not redundant |
| Water index after McFeeters | NDVI | -0.97 | redundant |
| Modified water index (supplement) | NDVI | -0.76 | not redundant |

**Outcome: channels in use.** Above 0.95 are only the measured bands B02 and B03 (0.97) and B03 and B04 (0.96).

**Decision.** The maximum building height and the water index after McFeeters stay out, the modified water index is used. The measured bands stay as measured. That a channel is not redundant does not yet make it an input; the weather values are decided in `weather_scalars` and `precipitation_window`.

**Limits.** Eight overpasses for the image channels, 73 for the weather. A correlation only finds linear likeness.
