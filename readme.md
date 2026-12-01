# Predicting and Clustering Runs Scored in Division-I Softball


### Introduction

This project analyzes the impact of various offensive statistics on run
generation in Division-I softball. Box scores from 2012-2025 were
collected, aggregated, and analyzed with an XGBoost model. SHAP scores
were pulled out to understand the importance of each feature on
generating runs. From here, k-means clustering was utilized for the year
2025 to understand the different offensive strategy of teams,
specifically whether teams were speed, contact, or power focused. These
clusters were analyzed to understand how many teams that made the NCAA
tournament were in each cluster.

I started with importing necessary packages and setting the format for
visualizations.

``` python
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from plotnine import (
    ggplot, aes, geom_density, geom_point, geom_smooth, geom_boxplot,
    theme_bw, theme, element_blank, labs, scale_fill_manual, scale_color_manual,
    position_dodge
)
import shap
import itertools
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
```

    c:\Users\SFU\AppData\Local\Programs\Python\Python313\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html

``` python
plain = theme_bw() + theme(                
    panel_grid_major=element_blank(),
    panel_grid_minor=element_blank(),
    panel_border=element_blank(),
    panel_background=element_blank(),
)
```

## Data

### Reading in the Data

Data was read in from one file for each year from R
(https://github.com/sportsdataverse/softballR-data/tree/main/data). Box
scores from 2012 through 2025 for Division-I teams were concatenated
into one file and read into python with pandas.

``` python
import pandas as pd
softball = pd.read_csv(r"C:\Users\SFU\Downloads\MachineLearning\softball_hitting_combined.csv")
```

    C:\Users\SFU\AppData\Local\Temp\ipykernel_19472\2803597404.py:2: DtypeWarning: Columns (74: sv, 75: ord_appeared) have mixed types. Specify dtype option on import or set low_memory=False.

``` python
softball.shape
```

    (2613272, 80)

``` python
softball.columns
```

    Index(['game_id', 'player', 'pos', 'g', 'po', 'rbi', 'app', 'a', 'gs', 'e',
           'adv', 'ip', 'ha', 'ab', 'ci', 'r', 'pb', 'r_2', 'h', 'sba', 'er', 'bb',
           'x2b', 'rfc', 'csb', 'tc', 'idp', 'x3b', 'so', 'tb', 'rci', 'hr', 'sho',
           'tp', 'bf', 'ibb', 'bb_2', 'p_oab', 'hbp', 'x2b_a', 'x3b_a', 'sf',
           'hr_a', 'lob', 'sh', 'cso', 'wp', 'k', 'kl', 'bk', 'dp', 'hb', 'kl_2',
           'gdp', 'tp_2', 'ibb_2', 'cg', 'sb', 'inh_run', 'cs', 'picked',
           'inh_run_score', 'go', 'sha', 'sfa', 'fo', 'cia', 'tuer', 'rerr',
           'pitches', 'go_2', 'fo_2', 'w', 'l', 'sv', 'ord_appeared', 'team',
           'opponent', 'game_date', 'season'],
          dtype='str')

### Exploratory Data Analysis and Data Cleaning

The data contains 2,613,272 rows and 80 columns. The columns were
inspected to figure out which offensive statistics should be pulled out
for the model. Anythng with “\_a” at the end is an opponent statistic
and was not included for further analysis. RBIs were taken out, as they
directly lead to a run being scored. The specific offensive statistics I
ended with included at-bats (ab), runs (r), hits (h), doubles (x2b),
triples (x3b), home runs (hr), walks (bb), hit by pitches (hbp),
sacrifice flies (sf), sacrifice hits (sh), strikeouts (k), double plays
(dp), stolen bases (sb), caught stolen bases (csb), picked (picked),
ground outs (go), and fly outs (fo). These values were grouped by
game_id, team, and season to create one row for each team by game.

``` python
softball_grouped = softball.groupby(['game_id', 'team', 'season'])[[ 'ab', 'r', 'h', 'x2b', 'x3b', 'tb', 'hr',
                                                                    'bb', 'hbp', 'sf', 'sh', 'k', 'dp',
                                                                    'sb', 'csb','picked', 'go', 'fo']].sum().reset_index()
```

``` python
softball_grouped.shape
```

    (205133, 21)

The grouped dataset has 205,133 rows and 21 columns.

``` python
softball_grouped.groupby('season').apply(
    lambda x: x.isna().sum()
)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | game_id | team | ab | r | h | x2b | x3b | tb | hr | bb | hbp | sf | sh | k | dp | sb | csb | picked | go | fo |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| season |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 2012 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2013 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2014 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2015 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2016 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2017 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2018 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2019 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2020 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2021 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2022 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2023 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2024 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2025 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

</div>

An analysis of missing values by season shows that there are no missing
values across any season. This could be misleading, as zeros could have
been input for the data when the variable was actually missing. This
will be explored in the following preprocessing with the describe
function and value counts.

``` python
softball_grouped.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | game_id | season | ab | r | h | x2b | x3b | tb | hr | bb | hbp | sf | sh | k | dp | sb | csb | picked | go | fo |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| count | 2.051330e+05 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.00000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 | 205133.000000 |
| mean | 2.127160e+06 | 2018.509684 | 25.747471 | 4.281315 | 7.043898 | 1.118850 | 0.14883 | 8.280886 | 0.615864 | 2.730526 | 0.538475 | 0.200260 | 0.514988 | 4.420942 | 0.269771 | 0.943198 | 0.082683 | 0.000034 | 6.557726 | 6.271122 |
| std | 1.650396e+06 | 4.135208 | 4.750036 | 3.623842 | 3.523843 | 1.189031 | 0.40585 | 6.952985 | 0.924714 | 2.120091 | 0.812975 | 0.467408 | 0.775414 | 2.905843 | 0.529119 | 1.322399 | 0.431605 | 0.005842 | 3.607881 | 3.485545 |
| min | 1.074010e+05 | 2012.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 25% | 9.013150e+05 | 2015.000000 | 23.000000 | 1.000000 | 4.000000 | 0.000000 | 0.00000 | 2.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 2.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 4.000000 | 4.000000 |
| 50% | 1.922679e+06 | 2018.000000 | 26.000000 | 3.000000 | 7.000000 | 1.000000 | 0.00000 | 8.000000 | 0.000000 | 2.000000 | 0.000000 | 0.000000 | 0.000000 | 4.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 7.000000 | 6.000000 |
| 75% | 2.210533e+06 | 2022.000000 | 28.000000 | 6.000000 | 9.000000 | 2.000000 | 0.00000 | 13.000000 | 1.000000 | 4.000000 | 1.000000 | 0.000000 | 1.000000 | 6.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 9.000000 | 9.000000 |
| max | 6.386049e+06 | 2025.000000 | 65.000000 | 35.000000 | 28.000000 | 10.000000 | 5.00000 | 72.000000 | 13.000000 | 22.000000 | 8.000000 | 5.000000 | 7.000000 | 27.000000 | 5.000000 | 32.000000 | 11.000000 | 1.000000 | 32.000000 | 31.000000 |

</div>

The describe function shows a few concerning pieces. Having a minimum
value of zero for at-bats (ab) should not be the case, as every game
requires at least twenty-one at-bats to constitute a full seven-inning
game. Other values with a minimum of zero could be the case if a
specific team struggled in a game and had no hits or other statistics,
which will be further analyzed by showing the mean, minimum, and maximum
values for each year.

``` python
numeric_columns = softball_grouped.select_dtypes(include=np.number).columns

summary_by_season = (
    softball_grouped.groupby('season')[numeric_columns]
      .agg(['mean', 'min', 'max'])
      .round(3)
)

summary_by_season
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead tr th {
        text-align: left;
    }
&#10;    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">game_id</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">season</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">ab</th>
<th data-quarto-table-cell-role="th">r</th>
<th data-quarto-table-cell-role="th">...</th>
<th data-quarto-table-cell-role="th">csb</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">picked</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">go</th>
<th colspan="3" data-quarto-table-cell-role="th"
data-halign="left">fo</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">...</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
<th data-quarto-table-cell-role="th">mean</th>
<th data-quarto-table-cell-role="th">min</th>
<th data-quarto-table-cell-role="th">max</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th">season</th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
</tr>
</thead>
<tbody>
<tr>
<td data-quarto-table-cell-role="th">2012</td>
<td>908187.264</td>
<td>893760</td>
<td>2163925</td>
<td>2012.0</td>
<td>2012</td>
<td>2012</td>
<td>22.140</td>
<td>0.0</td>
<td>39.0</td>
<td>2.690</td>
<td>...</td>
<td>5.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>5.846</td>
<td>0.0</td>
<td>17.0</td>
<td>4.960</td>
<td>0.0</td>
<td>14.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2013</td>
<td>792231.310</td>
<td>781217</td>
<td>805008</td>
<td>2013.0</td>
<td>2013</td>
<td>2013</td>
<td>26.181</td>
<td>13.0</td>
<td>62.0</td>
<td>4.273</td>
<td>...</td>
<td>11.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>7.516</td>
<td>0.0</td>
<td>25.0</td>
<td>6.666</td>
<td>0.0</td>
<td>25.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2014</td>
<td>1928347.728</td>
<td>1917822</td>
<td>1940702</td>
<td>2014.0</td>
<td>2014</td>
<td>2014</td>
<td>26.074</td>
<td>13.0</td>
<td>60.0</td>
<td>4.390</td>
<td>...</td>
<td>6.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>7.444</td>
<td>0.0</td>
<td>21.0</td>
<td>6.699</td>
<td>0.0</td>
<td>23.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2015</td>
<td>1951147.158</td>
<td>1940801</td>
<td>1963470</td>
<td>2015.0</td>
<td>2015</td>
<td>2015</td>
<td>26.253</td>
<td>13.0</td>
<td>55.0</td>
<td>4.797</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>7.456</td>
<td>0.0</td>
<td>27.0</td>
<td>6.765</td>
<td>0.0</td>
<td>24.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2016</td>
<td>373481.701</td>
<td>362562</td>
<td>385624</td>
<td>2016.0</td>
<td>2016</td>
<td>2016</td>
<td>26.189</td>
<td>9.0</td>
<td>58.0</td>
<td>4.522</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>1</td>
<td>7.526</td>
<td>0.0</td>
<td>27.0</td>
<td>6.896</td>
<td>0.0</td>
<td>27.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2017</td>
<td>1893013.879</td>
<td>1882307</td>
<td>1905175</td>
<td>2017.0</td>
<td>2017</td>
<td>2017</td>
<td>26.135</td>
<td>12.0</td>
<td>65.0</td>
<td>4.301</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>7.514</td>
<td>0.0</td>
<td>32.0</td>
<td>7.063</td>
<td>0.0</td>
<td>27.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2018</td>
<td>117810.126</td>
<td>107401</td>
<td>129819</td>
<td>2018.0</td>
<td>2018</td>
<td>2018</td>
<td>26.156</td>
<td>12.0</td>
<td>65.0</td>
<td>4.229</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>7.491</td>
<td>0.0</td>
<td>27.0</td>
<td>7.022</td>
<td>0.0</td>
<td>25.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2019</td>
<td>1692144.729</td>
<td>1676944</td>
<td>1733411</td>
<td>2019.0</td>
<td>2019</td>
<td>2019</td>
<td>26.033</td>
<td>8.0</td>
<td>64.0</td>
<td>4.373</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>7.253</td>
<td>0.0</td>
<td>27.0</td>
<td>7.057</td>
<td>0.0</td>
<td>27.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2020</td>
<td>1859995.305</td>
<td>1852068</td>
<td>1973168</td>
<td>2020.0</td>
<td>2020</td>
<td>2020</td>
<td>25.751</td>
<td>13.0</td>
<td>62.0</td>
<td>4.489</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>1</td>
<td>6.908</td>
<td>0.0</td>
<td>27.0</td>
<td>6.676</td>
<td>0.0</td>
<td>23.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2021</td>
<td>2037721.836</td>
<td>2008053</td>
<td>2081575</td>
<td>2021.0</td>
<td>2021</td>
<td>2021</td>
<td>26.008</td>
<td>13.0</td>
<td>59.0</td>
<td>4.307</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>1</td>
<td>6.998</td>
<td>0.0</td>
<td>27.0</td>
<td>6.979</td>
<td>0.0</td>
<td>31.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2022</td>
<td>2208403.061</td>
<td>2167162</td>
<td>2276200</td>
<td>2022.0</td>
<td>2022</td>
<td>2022</td>
<td>25.938</td>
<td>13.0</td>
<td>56.0</td>
<td>4.370</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>6.805</td>
<td>0.0</td>
<td>25.0</td>
<td>6.946</td>
<td>0.0</td>
<td>23.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2023</td>
<td>2383456.915</td>
<td>2366152</td>
<td>2967005</td>
<td>2023.0</td>
<td>2023</td>
<td>2023</td>
<td>25.822</td>
<td>12.0</td>
<td>60.0</td>
<td>4.212</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>0</td>
<td>6.827</td>
<td>0.0</td>
<td>24.0</td>
<td>7.318</td>
<td>0.0</td>
<td>27.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2024</td>
<td>4618723.969</td>
<td>4472783</td>
<td>5336307</td>
<td>2024.0</td>
<td>2024</td>
<td>2024</td>
<td>25.910</td>
<td>11.0</td>
<td>54.0</td>
<td>4.310</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>1</td>
<td>6.962</td>
<td>0.0</td>
<td>26.0</td>
<td>7.423</td>
<td>0.0</td>
<td>25.0</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2025</td>
<td>6323173.529</td>
<td>6304752</td>
<td>6386049</td>
<td>2025.0</td>
<td>2025</td>
<td>2025</td>
<td>25.832</td>
<td>0.0</td>
<td>64.0</td>
<td>4.743</td>
<td>...</td>
<td>0.0</td>
<td>0.0</td>
<td>0</td>
<td>1</td>
<td>0.000</td>
<td>0.0</td>
<td>0.0</td>
<td>0.000</td>
<td>0.0</td>
<td>0.0</td>
</tr>
</tbody>
</table>

<p>14 rows × 60 columns</p>
</div>

From this table, a few pieces concern me. The at-bats variable having a
minimum value of zero for 2012 and 2025 is something that needs to be
investigated. Caught stolen bases and picked has a mean of zero for most
years, and both ground outs and fly outs have a minimum value of zero
for all years. This makes it more likely that these variables were
technically missing and input as zero, so they will be dropped before
running the model. To double check that the majority value is zero, a
value counts function was ran on some of these variables.

``` python
softball_grouped['fo'].value_counts()
```

    fo
    6.0     24262
    7.0     23266
    5.0     22393
    8.0     20830
    4.0     18538
    0.0     17555
    9.0     17433
    3.0     13601
    10.0    13018
    11.0     9080
    2.0      8145
    12.0     5818
    1.0      3586
    13.0     3482
    14.0     2002
    15.0      999
    16.0      540
    17.0      238
    18.0      129
    19.0       81
    20.0       53
    21.0       33
    22.0       23
    23.0       11
    24.0        7
    25.0        4
    27.0        4
    26.0        1
    31.0        1
    Name: count, dtype: int64

17,555 values were zero for fly outs. This is a large amount of games
with zero fly outs, which is highly unlikely. For this reason, I do not
trust this variable and will be dropping it prior to creating the model.

``` python
softball_grouped['go'].value_counts()
```

    go
    7.0     23438
    6.0     23382
    5.0     21270
    8.0     21198
    9.0     17658
    4.0     17397
    0.0     17261
    10.0    13978
    3.0     11977
    11.0    10298
    12.0     7012
    2.0      6903
    13.0     4466
    1.0      3076
    14.0     2652
    15.0     1542
    16.0      755
    17.0      394
    18.0      211
    19.0       99
    20.0       64
    21.0       32
    22.0       24
    23.0       16
    24.0       11
    25.0        7
    27.0        7
    26.0        3
    32.0        1
    30.0        1
    Name: count, dtype: int64

17,261 values were zero for ground outs. This is a large amount of games
with zero ground outs, which is highly unlikely. For this reason, I do
not trust this variable and will be dropping it prior to running it
through the model.

``` python
softball_grouped['picked'].value_counts()
```

    picked
    0    205126
    1         7
    Name: count, dtype: int64

Picked only has seven games where a runner got picked off. This is a
similar issue to the fly outs and ground outs variables above, so picked
will also be dropped prior to creating the model.

``` python
softball_grouped['csb'].value_counts()
```

    csb
    0.0     196888
    2.0       6395
    1.0       1101
    4.0        628
    3.0         56
    6.0         53
    5.0          9
    8.0          2
    11.0         1
    Name: count, dtype: int64

Caught stolen bases (csb) has 196,888 games with no runners getting
caught stealing. This also seems unrealistic, so csb will be dropped
prior to creating the model.

Variables were created for plate appearances (pa), singles (x1b),
average (avg), on-base percentange (obp), total bases (tb), and slugging
percentage (slg). These will help the model with more variables to
predict runs scored.

-Plate Appearances = At-Bats + Walks + Hit By Pitches + Sacrifice
Flies + Sacrifice Hits

-Singles = Hits - Doubles - Triples - Home Runs

-Average = Hits / At-Bats

-On-Base Percentage = (Hits + Walks + Hit By Pitches) / (At-Bats +
Walks + Hit By Pitches + Sacrifice Flies)

-Total Bases = Singles + (2XDoubles) + (3XTriples) + (4XHome Runs)

-Slugging Percentage = Total Bases / At-Bats

``` python
softball_grouped['pa'] = softball_grouped['ab'] + softball_grouped['bb'] + softball_grouped['hbp'] + softball_grouped['sf'] + softball_grouped['sh']
```

``` python
softball_grouped['x1b'] = softball_grouped['h'] - softball_grouped['x2b'] - softball_grouped['x3b'] - softball_grouped['hr']
```

``` python
softball_grouped['avg'] = round(softball_grouped['h']/softball_grouped['ab'].replace(0, np.nan), 3)
```

``` python
softball_grouped['obp'] = round((softball_grouped['h'] + softball_grouped['bb'] + softball_grouped['hbp'])/(softball_grouped['ab'] + softball_grouped['bb'] + softball_grouped['hbp'] + softball_grouped['sf']).replace(0, np.nan), 3)
```

``` python
softball_grouped['tb'] = softball_grouped['x1b'] + (2*softball_grouped['x2b'])+ (3*softball_grouped['x3b']) + (4*softball_grouped['hr'])
```

``` python
softball_grouped['slg'] = round(softball_grouped['tb']/softball_grouped['ab'].replace(0, np.nan), 3)
```

``` python
softball_grouped.columns
```

    Index(['game_id', 'team', 'season', 'ab', 'r', 'h', 'x2b', 'x3b', 'tb', 'hr',
           'bb', 'hbp', 'sf', 'sh', 'k', 'dp', 'sb', 'csb', 'picked', 'go', 'fo',
           'pa', 'x1b', 'avg', 'obp', 'slg'],
          dtype='str')

``` python
softball_grouped
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | game_id | team | season | ab | r | h | x2b | x3b | tb | hr | ... | sb | csb | picked | go | fo | pa | x1b | avg | obp | slg |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 107401 | Auburn | 2018 | 22.0 | 4.0 | 6.0 | 0.0 | 0.0 | 6.0 | 0.0 | ... | 2.0 | 0.0 | 0 | 10.0 | 6.0 | 31.0 | 6.0 | 0.273 | 0.452 | 0.273 |
| 1 | 107401 | Marshall | 2018 | 28.0 | 0.0 | 6.0 | 0.0 | 0.0 | 6.0 | 0.0 | ... | 2.0 | 0.0 | 0 | 10.0 | 2.0 | 29.0 | 6.0 | 0.214 | 0.241 | 0.214 |
| 2 | 107404 | Arizona St. | 2018 | 31.0 | 4.0 | 11.0 | 1.0 | 0.0 | 15.0 | 1.0 | ... | 0.0 | 0.0 | 0 | 10.0 | 5.0 | 34.0 | 9.0 | 0.355 | 0.412 | 0.484 |
| 3 | 107404 | Tennessee | 2018 | 28.0 | 7.0 | 6.0 | 2.0 | 0.0 | 14.0 | 2.0 | ... | 1.0 | 0.0 | 0 | 4.0 | 5.0 | 32.0 | 2.0 | 0.214 | 0.312 | 0.500 |
| 4 | 107405 | Bradley | 2018 | 25.0 | 8.0 | 10.0 | 5.0 | 0.0 | 15.0 | 0.0 | ... | 1.0 | 0.0 | 0 | 7.0 | 4.0 | 31.0 | 5.0 | 0.400 | 0.467 | 0.600 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 205128 | 6386030 | Texas Tech | 2025 | 22.0 | 1.0 | 3.0 | 0.0 | 0.0 | 3.0 | 0.0 | ... | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 23.0 | 3.0 | 0.136 | 0.174 | 0.136 |
| 205129 | 6386048 | Texas | 2025 | 29.0 | 10.0 | 12.0 | 3.0 | 0.0 | 21.0 | 2.0 | ... | 2.0 | 0.0 | 0 | 0.0 | 0.0 | 32.0 | 7.0 | 0.414 | 0.452 | 0.724 |
| 205130 | 6386048 | Texas Tech | 2025 | 28.0 | 4.0 | 8.0 | 0.0 | 0.0 | 8.0 | 0.0 | ... | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 29.0 | 8.0 | 0.286 | 0.310 | 0.286 |
| 205131 | 6386049 | Texas | 2025 | 25.0 | 3.0 | 6.0 | 1.0 | 0.0 | 10.0 | 1.0 | ... | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 29.0 | 4.0 | 0.240 | 0.310 | 0.400 |
| 205132 | 6386049 | Texas Tech | 2025 | 21.0 | 4.0 | 6.0 | 1.0 | 0.0 | 7.0 | 0.0 | ... | 1.0 | 0.0 | 0 | 0.0 | 0.0 | 27.0 | 5.0 | 0.286 | 0.407 | 0.333 |

<p>205133 rows × 26 columns</p>
</div>

After creating these columns, all of the new statistics appear in the
columns of the grouped dataset. The total rows is an odd number, which
shouldn’t be the case. Each game should have two corresponding teams, so
the total row count should be even. This will be investigated below.

``` python
game_counts = softball_grouped["game_id"].value_counts()
print(game_counts)
```

    game_id
    107401     2
    107404     2
    107405     2
    107406     2
    107409     2
              ..
    6370900    1
    6370929    1
    6371038    1
    6371050    1
    6371112    1
    Name: count, Length: 102586, dtype: int64

``` python
game_counts[game_counts == 1].count()
```

    np.int64(39)

There are 39 games that only have one team tracked and are missing the
other team. These games are missing the opponent, but they should not be
dropped since my model is predicting runs at the individual team level.

Before finalizing my data, I also changed the season data type to
datetime, specifically as a year.

``` python
softball_grouped['season'] = pd.to_datetime(softball_grouped['season'], format='%Y').dt.to_period('Y')
```

``` python
softball_grouped.dtypes
```

    game_id            int64
    team                 str
    season     period[Y-DEC]
    ab               float64
    r                float64
    h                float64
    x2b              float64
    x3b              float64
    tb               float64
    hr               float64
    bb               float64
    hbp              float64
    sf               float64
    sh               float64
    k                float64
    dp               float64
    sb               float64
    csb              float64
    picked             int64
    go               float64
    fo               float64
    pa               float64
    x1b              float64
    avg              float64
    obp              float64
    slg              float64
    dtype: object

The last piece of preprocessing on the data filtered out any values that
had an at-bats value of zero. This removes the issue found with 2012 and
2025 above.

``` python
softball_grouped = softball_grouped[softball_grouped['ab'] != 0]
softball_grouped
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | game_id | team | season | ab | r | h | x2b | x3b | tb | hr | ... | sb | csb | picked | go | fo | pa | x1b | avg | obp | slg |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 107401 | Auburn | 2018 | 22.0 | 4.0 | 6.0 | 0.0 | 0.0 | 6.0 | 0.0 | ... | 2.0 | 0.0 | 0 | 10.0 | 6.0 | 31.0 | 6.0 | 0.273 | 0.452 | 0.273 |
| 1 | 107401 | Marshall | 2018 | 28.0 | 0.0 | 6.0 | 0.0 | 0.0 | 6.0 | 0.0 | ... | 2.0 | 0.0 | 0 | 10.0 | 2.0 | 29.0 | 6.0 | 0.214 | 0.241 | 0.214 |
| 2 | 107404 | Arizona St. | 2018 | 31.0 | 4.0 | 11.0 | 1.0 | 0.0 | 15.0 | 1.0 | ... | 0.0 | 0.0 | 0 | 10.0 | 5.0 | 34.0 | 9.0 | 0.355 | 0.412 | 0.484 |
| 3 | 107404 | Tennessee | 2018 | 28.0 | 7.0 | 6.0 | 2.0 | 0.0 | 14.0 | 2.0 | ... | 1.0 | 0.0 | 0 | 4.0 | 5.0 | 32.0 | 2.0 | 0.214 | 0.312 | 0.500 |
| 4 | 107405 | Bradley | 2018 | 25.0 | 8.0 | 10.0 | 5.0 | 0.0 | 15.0 | 0.0 | ... | 1.0 | 0.0 | 0 | 7.0 | 4.0 | 31.0 | 5.0 | 0.400 | 0.467 | 0.600 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 205128 | 6386030 | Texas Tech | 2025 | 22.0 | 1.0 | 3.0 | 0.0 | 0.0 | 3.0 | 0.0 | ... | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 23.0 | 3.0 | 0.136 | 0.174 | 0.136 |
| 205129 | 6386048 | Texas | 2025 | 29.0 | 10.0 | 12.0 | 3.0 | 0.0 | 21.0 | 2.0 | ... | 2.0 | 0.0 | 0 | 0.0 | 0.0 | 32.0 | 7.0 | 0.414 | 0.452 | 0.724 |
| 205130 | 6386048 | Texas Tech | 2025 | 28.0 | 4.0 | 8.0 | 0.0 | 0.0 | 8.0 | 0.0 | ... | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 29.0 | 8.0 | 0.286 | 0.310 | 0.286 |
| 205131 | 6386049 | Texas | 2025 | 25.0 | 3.0 | 6.0 | 1.0 | 0.0 | 10.0 | 1.0 | ... | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 29.0 | 4.0 | 0.240 | 0.310 | 0.400 |
| 205132 | 6386049 | Texas Tech | 2025 | 21.0 | 4.0 | 6.0 | 1.0 | 0.0 | 7.0 | 0.0 | ... | 1.0 | 0.0 | 0 | 0.0 | 0.0 | 27.0 | 5.0 | 0.286 | 0.407 | 0.333 |

<p>205122 rows × 26 columns</p>
</div>

For the clustering piece of the project, I created another dataframe
that added up all offensive statistics for each team per season. Batting
average, on-base percentage, and slugging percentage were recalculated
based on these totals. Then, new variables were created to reflect
offensive style rather than quantitative amounts. Isolated power (iso),
stolen base opportunity rate, singles share, and strikeout ratio were
all created.

-Isolated Power = Slugging Percentage - Batting Average

-Stolen Base Opportunity Rate = Stolen Bases / (Singles + Walks)

-Singles Share = Singles / Hits

-Strikeout Ratio = Strikeouts / Plate Appearances

If these variables were not created, the clustering model would group
based on teams with higher numbers for offensive statistics and “better
offenses” rather than by offensive style.

``` python
team_totals = (
    softball_grouped.groupby(["team", "season"])
    .agg(
        {
            "ab": "sum",
            "h": "sum",
            'r': "sum",
            "x1b": "sum",
            "x2b": "sum",
            "x3b": "sum",
            "tb": "sum",
            "hr": "sum",
            "bb": "sum",
            "hbp": "sum",
            "sf": "sum",
            "sh": "sum",
            "k": "sum",
            "dp": "sum",
            "sb": "sum",
            "csb": "sum",
            "pa": "sum",
        }
    )
    .reset_index()
)
```

``` python
team_totals['avg'] = round(team_totals['h']/team_totals['ab'].replace(0, np.nan), 3)
team_totals['obp'] = round((team_totals['h'] + team_totals['bb'] + team_totals['hbp'])/(team_totals['ab'] + team_totals['bb'] + team_totals['hbp'] + team_totals['sf']).replace(0, np.nan), 3)
team_totals['slg'] = round(team_totals['tb']/team_totals['ab'].replace(0, np.nan), 3)
```

``` python
team_totals = team_totals[['team', 'season', 'pa', 'slg','avg', 'sb', 'h', 'bb', 'x3b', 'x1b', 'k', 'r']]
team_totals['iso'] = round(team_totals['slg']-team_totals['avg'], 3)
team_totals['sb opportunity rate'] = round(team_totals['sb']/(team_totals['x1b'] + team_totals['bb']).replace(0, np.nan), 3)
team_totals['single share'] = round(team_totals['x1b']/team_totals['h'], 3)
team_totals['strikeout ratio'] = round(team_totals['k']/team_totals['pa'], 3)
team_totals = team_totals[['team', 'season', 'iso', 'sb opportunity rate', 'single share', 'strikeout ratio', 'r']]
team_totals
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | team | season | iso | sb opportunity rate | single share | strikeout ratio | r |
|----|----|----|----|----|----|----|----|
| 0 | A&M-Corpus Christi | 2012 | 0.001 | 0.026 | 0.995 | 0.123 | 46.0 |
| 1 | A&M-Corpus Christi | 2013 | 0.076 | 0.039 | 0.844 | 0.170 | 134.0 |
| 2 | A&M-Corpus Christi | 2014 | 0.107 | 0.069 | 0.810 | 0.142 | 170.0 |
| 3 | A&M-Corpus Christi | 2015 | 0.099 | 0.110 | 0.782 | 0.112 | 170.0 |
| 4 | A&M-Corpus Christi | 2016 | 0.048 | 0.073 | 0.852 | 0.132 | 107.0 |
| ... | ... | ... | ... | ... | ... | ... | ... |
| 4503 | Youngstown St. | 2021 | 0.129 | 0.077 | 0.728 | 0.133 | 259.0 |
| 4504 | Youngstown St. | 2022 | 0.102 | 0.093 | 0.739 | 0.189 | 218.0 |
| 4505 | Youngstown St. | 2023 | 0.087 | 0.157 | 0.757 | 0.149 | 200.0 |
| 4506 | Youngstown St. | 2024 | 0.119 | 0.102 | 0.742 | 0.155 | 267.0 |
| 4507 | Youngstown St. | 2025 | 0.082 | 0.051 | 0.808 | 0.144 | 208.0 |

<p>4508 rows × 7 columns</p>
</div>

### Visualizations

``` python
g_1 = (
    ggplot(softball_grouped, aes(x="go", y="r"))
    + geom_point(color='blue', alpha=0.3)
    + labs(x="Ground Outs", y="Runs", title="Runs V. Ground Outs")
    + geom_smooth(method='lm')
    + plain
)
g_1
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-32-output-1.png"
width="640" height="480" />

The first plot shows the number of ground outs and its impact on runs. A
negative trendline is present, showing that runs decrease as ground outs
increase.

``` python
g_2 = (
    ggplot(softball_grouped, aes(x="fo", y="r"))
    + geom_point(color="blue", alpha=0.3)
    + labs(x="Fly Outs", y="Runs", title="Runs V. Fly Outs")
    + geom_smooth(method='lm')
    + plain
)
g_2
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-33-output-1.png"
width="640" height="480" />

The second plot shows the number of fly outs and its impact on runs. A
slight positive trendline is present, showing that runs slightly
increase as fly outs increase.

``` python
g_3 = (
    ggplot(softball_grouped, aes(x="season", y="r"))
    + geom_point(alpha=0.7)
    + labs(x="Season", y="Runs", title="Runs V. Season")
    + plain
)
g_3
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-34-output-1.png"
width="640" height="480" />

The third plot shows a breakdown of runs scored over each season. This
is a lot of information to process, specifically because the graph uses
the softball_grouped data that is taken at the individual game level. A
better graph is shown below.

``` python
team_totals['season'] = team_totals['season'].dt.year
g_4 = (
    ggplot(team_totals, aes(x="season", y="r"))
    + geom_point(color="blue", alpha=0.3)
    + labs(x="Season", y="Runs", title="Runs V. Season (Team Level)")
    + geom_smooth(method='lm')
    + plain
)
g_4
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-35-output-1.png"
width="640" height="480" />

For the final plot, I created a visualization of runs scored by season
at the team level with the team_totals data. There is a clear trend of
more runs being scored over time from 2023 to 2025. This follows the
trend of softball having an enhanced focus on offense over the past few
seasons.

After creating the visualizations, the ground outs, fly outs, picked,
and caught stolen bases variables were all dropped.

``` python
softball_grouped = softball_grouped.drop(columns=['go', 'fo', 'picked', 'csb'])
```

## Methods

The machine learning methods I am pursuing include XGBoost and k-means
clustering. XGBoost is the strongest way to build a model when compared
to random forest bagging and decision trees. With a moderate number of
offensive statistics to analyze in complex relationships, large amounts
of data in a tabular format, and the goal of driving high predictive
accuracy, XGBoost is the best model to utilize. XGBoost does have
limitations with a variety of parameters to tune and limited
interpretability, but these limitations are outweighed by the benefits
that it provides on the dataset for this analysis.

K-means clustering is an unsupervised method of clustering that finds
clusters based on centroids. This is best to find inherent groupings
already present in the data, which aligns with analyzing clusters
already present for one year of team offensive stats. This method of
clustering is very simple to implement, scales to large amounts of data
(64 teams for Division I softball tournament), guarantees a convergence
to a solution, and generalizes to clusters of different shapes and
sizes. A few downsides include the fact of choosing k manually, the
solution depending on initial centroid values, and the method struggling
with outliers and a high number of variables. With limited clusters
needed to classify offensive strategy, a moderate number of offensive
variables to utilize for clusters, and a great way to show groups
already present, k-means is the best method for clustering offensive
strategy by NCAA tournament team for the 2025 season.

## Models and Results

### XGBoost Model

A training dataset was created for the years 2012 through 2023, and a
test dataset was created for the years 2024 and 2025.

``` python
Xtraining = softball_grouped[(softball_grouped['season'] >= '2012') & (softball_grouped['season'] < '2024')]
Xtest = softball_grouped[(softball_grouped['season'] >= '2024')]
```

``` python
Xtraining.shape
```

    (172252, 22)

``` python
Xtest.shape
```

    (32870, 22)

The training dataset has 172,252 rows and 22 variables. The test dataset
has 32,870 rows and 22 variables.

The Ytraining and Ytest variables were created by pulling runs out of
each of those year segments. Finally, runs was removed from the
Xtraining and Xtest datasets to avoid the predicted variable getting
leaked into the predictor variables.

``` python
Ytraining = softball_grouped.loc[(softball_grouped['season'] >= '2012') & (softball_grouped['season'] < '2024'), 'r']
Ytest = softball_grouped.loc[softball_grouped['season'] >= '2024', 'r']
```

``` python
Xtraining = Xtraining.drop(columns=['r', 'game_id', 'team', 'season'], errors='ignore')
Xtest = Xtest.drop(columns=['r', 'game_id', 'team', 'season'], errors='ignore')
```

An XGBoost model was created utilizing regression squared error since
runs is a continuous variable. The root mean squared error and r-squared
values were printed out to get a baseline metric to compared the tuned
model with.

``` python
model = xgb.XGBRegressor(objective='reg:squarederror',
                         n_estimators=100, random_state=42)
model.fit(Xtraining, Ytraining)
y_pred = model.predict(Xtest)

rmse = np.sqrt(mean_squared_error(Ytest, y_pred))
r2 = r2_score(Ytest, y_pred)

print(f'RMSE: {rmse:.3f}')
print(f'R²: {r2:.3f}')
```

    RMSE: 1.677
    R²: 0.799

An r-squared value of 0.799 means that 79.9% of the variation in runs
scored can be accounted for by the variables in the model.

``` python
param_grid = {
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

dtrain = xgb.DMatrix(Xtraining, label=Ytraining)

results = []

for max_depth, learning_rate, subsample, colsample_bytree in itertools.product(
    param_grid['max_depth'],
    param_grid['learning_rate'],
    param_grid['subsample'],
    param_grid['colsample_bytree']
):

    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': max_depth,
        'eta': learning_rate,
        'subsample': subsample,
        'colsample_bytree': colsample_bytree,
        'seed': 42,
        'tree_method': 'hist'
    }

    cv_results = xgb.cv(
        params=params,
        dtrain=dtrain,
        num_boost_round=1000,
        nfold=3,
        early_stopping_rounds=20,
        metrics='rmse',
        seed=42,
        verbose_eval=False
    )

    best_rmse = cv_results['test-rmse-mean'].iloc[-1]
    best_round = len(cv_results)

    results.append({
        'max_depth': max_depth,
        'learning_rate': learning_rate,
        'subsample': subsample,
        'colsample_bytree': colsample_bytree,
        'best_rmse': best_rmse,
        'best_round': best_round
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='best_rmse',
    ascending=True
)

print(results_df.head())

best_params = results_df.iloc[0]

print("Best parameters:")
print(best_params)
```

        max_depth  learning_rate  subsample  colsample_bytree  best_rmse  \
    24          9           0.01        0.8               0.8   1.837820   
    26          9           0.01        1.0               0.8   1.840176   
    25          9           0.01        0.8               1.0   1.840530   
    12          6           0.01        0.8               0.8   1.845539   
    13          6           0.01        0.8               1.0   1.846370   

        best_round  
    24         858  
    26        1000  
    25         918  
    12        1000  
    13        1000  
    Best parameters:
    max_depth             9.00000
    learning_rate         0.01000
    subsample             0.80000
    colsample_bytree      0.80000
    best_rmse             1.83782
    best_round          858.00000
    Name: 24, dtype: float64

When running various parameters through the model, the best combination
was as follows:

-Max Depth = 9 - Each tree will grow nine levels deep.

-Learning Rate = 0.01 - Model will learn slowly and requires a large
number of trees to reach optimal performance.

-Subsample = 0.80 - 80% of the training rows are selected before growing
each tree.

-Column Sample By Tree = 0.80 - 80% of columns are selected when
building each tree.

-Best RMSE = 1.84 - The lowest root mean squared error value was roughly
1.84.

-Best Round = 858 - There should be 858 boosting rounds.

``` python
def r2_eval(y_pred, dtrain):
    y_true = dtrain.get_label()
    return "r2", r2_score(y_true, y_pred)

params_tuned = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 9,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eta": 0.01,
    "tree_method": "hist",
    "seed": 111111,
    "nthread": 2,
}

n_final = 858
history_tuned = {}

xgb_tuned = xgb.train(
    params=params_tuned,
    dtrain=dtrain,
    num_boost_round=n_final,
    evals=[(dtrain, "train")],
    evals_result=history_tuned,
    custom_metric=r2_eval,
    verbose_eval=50
)
```

    [0] train-rmse:3.57407  train-r2:0.01361
    [50]    train-rmse:2.66817  train-r2:0.45027
    [100]   train-rmse:2.19941  train-r2:0.62646
    [150]   train-rmse:1.96880  train-r2:0.70069
    [200]   train-rmse:1.85300  train-r2:0.73486
    [250]   train-rmse:1.79227  train-r2:0.75195
    [300]   train-rmse:1.75700  train-r2:0.76162
    [350]   train-rmse:1.73429  train-r2:0.76774
    [400]   train-rmse:1.71785  train-r2:0.77213
    [450]   train-rmse:1.70504  train-r2:0.77551
    [500]   train-rmse:1.69484  train-r2:0.77819
    [550]   train-rmse:1.68624  train-r2:0.78043
    [600]   train-rmse:1.67888  train-r2:0.78235
    [650]   train-rmse:1.67262  train-r2:0.78397
    [700]   train-rmse:1.66704  train-r2:0.78541
    [750]   train-rmse:1.66238  train-r2:0.78660
    [800]   train-rmse:1.65763  train-r2:0.78782
    [850]   train-rmse:1.65279  train-r2:0.78906
    [857]   train-rmse:1.65216  train-r2:0.78922

This initial model still had total bases included, which was skewing the
model since total bases directly correlates with runs scored. For this
reason, total bases was dropped from the model before running it one
final time with the tuned parameters.

``` python
Xtraining = Xtraining.drop(columns='tb')
Xtest = Xtest.drop(columns='tb')
```

``` python
dtrain = xgb.DMatrix(Xtraining, label=Ytraining)
```

``` python
def r2_eval(y_pred, dtrain):
    y_true = dtrain.get_label()
    return "r2", r2_score(y_true, y_pred)

params_tuned = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 9,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eta": 0.01,
    "tree_method": "hist",
    "seed": 111111,
    "nthread": 2,
}

n_final = 858
history_tuned = {}

xgb_tuned = xgb.train(
    params=params_tuned,
    dtrain=dtrain,
    num_boost_round=n_final,
    evals=[(dtrain, "train")],
    evals_result=history_tuned,
    custom_metric=r2_eval,
    verbose_eval=50
)
```

    [0] train-rmse:3.57542  train-r2:0.01286
    [50]    train-rmse:2.66872  train-r2:0.45004
    [100]   train-rmse:2.19709  train-r2:0.62725
    [150]   train-rmse:1.96246  train-r2:0.70261
    [200]   train-rmse:1.84747  train-r2:0.73644
    [250]   train-rmse:1.78653  train-r2:0.75354
    [300]   train-rmse:1.75143  train-r2:0.76313
    [350]   train-rmse:1.72848  train-r2:0.76930
    [400]   train-rmse:1.71258  train-r2:0.77352
    [450]   train-rmse:1.70077  train-r2:0.77664
    [500]   train-rmse:1.69104  train-r2:0.77918
    [550]   train-rmse:1.68335  train-r2:0.78119
    [600]   train-rmse:1.67683  train-r2:0.78288
    [650]   train-rmse:1.67092  train-r2:0.78441
    [700]   train-rmse:1.66574  train-r2:0.78574
    [750]   train-rmse:1.66126  train-r2:0.78689
    [800]   train-rmse:1.65638  train-r2:0.78814
    [850]   train-rmse:1.65132  train-r2:0.78943
    [857]   train-rmse:1.65062  train-r2:0.78961

This ending model gives an rmse value of 1.65062 and an r-squared value
of 0.78961. The model still accounts for 79% of the variation in runs
based on the offensive variables included!

### SHAP Values

SHAP values were created to understand the model and its most important
variables.

``` python
X_shap = Xtraining.sample(
    n=1000,
    random_state=42
)
explainer = shap.TreeExplainer(xgb_tuned)   
shap_values = explainer(X_shap)           
```

``` python
shap.plots.bar(shap_values, max_display=10)  
```

![](SoftballProjectPrework_files/figure-commonmark/cell-49-output-1.png)

The most important variables for runs are slugging percentage, plate
appearances, strikeouts, stolen bases, on-base percentage, home runs,
sacrifice flies, doubles, and singles. This chart doesn’t show whether
these metrics help or hurt run generation, so a beeswarm plot was
created to achieve this distinction.

``` python
shap.plots.beeswarm(shap_values, max_display=25)   
```

![](SoftballProjectPrework_files/figure-commonmark/cell-50-output-1.png)

The beeswarm plot reveals a few surprising trends: higher rates of
singles, batting average, and sacrifice bunts actually negatively impact
run generation. This is a notable finding, especially since many
softball programs still heavily rely on the sacrifice bunt to advance
runners.

### Clustering Model

The sixty-four teams that made the NCAA tournament in 2025 were selected
and utilized as a subset of the team_totals data. This data dropped team
and season so only numeric variables would remain. These numeric
variables were standardized to share a common scale. Finally, these
scaled features were put into a dataframe to be utilized in the
clustering model.

``` python
from sklearn.preprocessing import StandardScaler
regionals = ['Alabama', 'Arizona', 'Arizona St.', 'Arkansas', 'Auburn', 'Belmont', 'Binghamton', 'Boston U.', 'Brown', 'California', 'Clemson', 'Coastal Carolina',
             'Duke', 'Elon', 'Eastern Ill.', 'Fla. Atlantic', 'Florida', 'Florida St.', 'Georgia', 'Georgia Tech', 'Grand Canyon', 'Howard', 'Indiana', 'Jackson St.',
             'Kentucky', 'Liberty', 'LSU', 'Marist', 'Mercer', 'Miami (OH)', 'Michigan', 'Mississippi St.', 'Nebraska', 'North Florida', 'North Carolina', 'Northwestern', 
             'Ohio St.', 'Oklahoma', 'Oklahoma St.', 'Ole Miss', 'Omaha', 'Oregon', 'Robert Morris', 'Saint Francis', 'Saint Louis', 'San Diego St.', 'Santa Clara', 'South Carolina',
             'Southeastern La.', 'South Fla.', 'Stanford', 'Tennessee', 'Texas', 'Texas A&M', 'Texas Tech', 'UCF','UConn', 'UCLA', 'UC Santa Barbara', 'USC Upstate',
             'Virginia', 'Virginia Tech', 'Washington', 'Weber St.']
X = team_totals[(team_totals['season'] == 2025) & (team_totals['team'].isin(regionals))].copy()
features = X.drop(columns=['team', 'season', 'r'])
scaler = StandardScaler()
x = pd.DataFrame(scaler.fit_transform(features), columns=features.columns, index=X.index)
```

An elbow plot was created to try and find the correct number of clusters
that should be utilized for the data.

``` python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score  
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from plotnine import *

def kmeans_wss(k, x):
    km = KMeans(
        n_clusters=int(k),       
        n_init=25,               
        max_iter=100,             
        random_state=12345,       
        algorithm="lloyd"         
    ).fit(x)
    return float(km.inertia_)     


ks = list(range(2, 16))                          
wss = [kmeans_wss(k, x) for k in ks]      

elbow = pd.DataFrame({"k": ks, "wss": wss})      

g_elbow = (
    ggplot(elbow, aes(x="k", y="wss"))          
    + theme_bw(base_size=22)                   
    + geom_point(color="blue")                 
    + geom_line()                               
    + scale_x_continuous(breaks=ks)            
    + labs(
        x="Number of Clusters",
        y="Within Cluster\nSum of Squares",
        title="Elbow Method"
    )
    + theme(                                   
        panel_grid_major=element_blank(),
        panel_grid_minor=element_blank(),
        panel_border=element_blank(),
        panel_background=element_blank()
    )
)

g_elbow
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-52-output-1.png"
width="640" height="480" />

To complement the elbow method, the silhouette method was utilized to
find the necessary number of clusters.

``` python
def silhouette_for_k(k, x):
    km = KMeans(
        n_clusters=int(k),
        n_init=25,
        max_iter=100,
        random_state=12345,
        algorithm="lloyd"
    ).fit(x)
    return float(silhouette_score(x, km.labels_, metric="euclidean"))


sil_vals = [silhouette_for_k(k, x) for k in ks]   
sil_df = pd.DataFrame({"k": ks, "silhouette": sil_vals})

best_row = sil_df.loc[sil_df["silhouette"].idxmax()]
best_k = int(best_row["k"])
best_sil = float(best_row["silhouette"])

print(sil_df.round(3).to_string(index=False))
print(f"\nBest k by average silhouette: k={best_k}, silhouette={best_sil:.3f}")
```

     k  silhouette
     2       0.282
     3       0.295
     4       0.298
     5       0.297
     6       0.257
     7       0.246
     8       0.270
     9       0.276
    10       0.281
    11       0.287
    12       0.264
    13       0.258
    14       0.255
    15       0.259

    Best k by average silhouette: k=4, silhouette=0.298

``` python
g_sil = (
    ggplot(sil_df, aes(x="k", y="silhouette"))
    + theme_bw()                                               
    + geom_point(color="blue")                                 
    + geom_line()                                              
    + geom_vline(xintercept=best_k, linetype="dashed", alpha=0.5)
    + annotate("text", x=best_k, y=best_sil,
               label=f"Best k = {best_k}\nSil = {best_sil:.3f}",
               va="bottom", ha="left", size=8)
    + scale_x_continuous(breaks=ks)                             
    + labs(
        x="Number of Clusters",
        y="Average Silhouette",
        title="Silhouette Method"
    )
    + theme(                                                    
        panel_grid_major=element_blank(),
        panel_grid_minor=element_blank(),
        panel_border=element_blank(),
        panel_background=element_blank()
    )
)

g_sil
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-54-output-1.png"
width="640" height="480" />

Four clusters was specified as the best number of clusters. However,
knowing softball and the traditional different styles of offense, three
clusters will be chosen for the model. Softball offenses are split into
power, speed, and contact, so three clusters makes the most sense when
analyzing offensive style. At the end of building the model, the cluster
was assigned back to each team in order to analyze the teams in each
cluster.

``` python
kmeans3 = KMeans(
    n_clusters=3,        
    n_init=25,          
    max_iter=100,        
    random_state=1234,   
    algorithm="lloyd"    
).fit(x)          

print(f"Within-cluster sum of squares: {kmeans3.inertia_:.1f}")
print(f"Average silhouette:            {silhouette_score(x, kmeans3.labels_):.3f}")

X["cluster"] = kmeans3.labels_   
```

    Within-cluster sum of squares: 136.0
    Average silhouette:            0.295

``` python
X['cluster'].value_counts()
```

    cluster
    2    29
    1    25
    0    10
    Name: count, dtype: int64

Ten teams fall into cluster zero, twenty-five teams fall into cluster
one, and twenty-nine teams fall into cluster two.

Each cluster was pulled into its own variable for further analysis.
Then, a heatmap was created for all of the variables based on cluster
centers.

``` python
cluster0 = X[X["cluster"] == 0]
```

``` python
cluster1 = X[X["cluster"] == 1]
```

``` python
cluster2 = X[X["cluster"] == 2]
```

``` python
cluster0.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | season | iso | sb opportunity rate | single share | strikeout ratio | r | cluster |
|----|----|----|----|----|----|----|----|
| count | 10.0 | 10.000000 | 10.000000 | 10.000000 | 10.000000 | 10.000000 | 10.0 |
| mean | 2025.0 | 0.168800 | 0.240900 | 0.706000 | 0.117800 | 369.300000 | 0.0 |
| std | 0.0 | 0.035611 | 0.051806 | 0.038624 | 0.029043 | 71.079064 | 0.0 |
| min | 2025.0 | 0.108000 | 0.192000 | 0.663000 | 0.075000 | 264.000000 | 0.0 |
| 25% | 2025.0 | 0.165750 | 0.198500 | 0.677500 | 0.100000 | 317.000000 | 0.0 |
| 50% | 2025.0 | 0.174500 | 0.211500 | 0.699500 | 0.112500 | 375.500000 | 0.0 |
| 75% | 2025.0 | 0.179750 | 0.294000 | 0.720500 | 0.131750 | 413.000000 | 0.0 |
| max | 2025.0 | 0.229000 | 0.318000 | 0.772000 | 0.177000 | 496.000000 | 0.0 |

</div>

``` python
cluster1.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | season | iso | sb opportunity rate | single share | strikeout ratio | r | cluster |
|----|----|----|----|----|----|----|----|
| count | 25.0 | 25.00000 | 25.000000 | 25.000000 | 25.000000 | 25.000000 | 25.0 |
| mean | 2025.0 | 0.24032 | 0.116720 | 0.622960 | 0.129040 | 398.240000 | 1.0 |
| std | 0.0 | 0.03979 | 0.037538 | 0.035248 | 0.024513 | 67.077865 | 0.0 |
| min | 2025.0 | 0.18300 | 0.054000 | 0.499000 | 0.097000 | 280.000000 | 1.0 |
| 25% | 2025.0 | 0.21400 | 0.082000 | 0.609000 | 0.112000 | 352.000000 | 1.0 |
| 50% | 2025.0 | 0.23000 | 0.129000 | 0.632000 | 0.123000 | 401.000000 | 1.0 |
| 75% | 2025.0 | 0.25500 | 0.139000 | 0.642000 | 0.135000 | 454.000000 | 1.0 |
| max | 2025.0 | 0.36500 | 0.204000 | 0.668000 | 0.189000 | 495.000000 | 1.0 |

</div>

``` python
cluster2.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | season | iso | sb opportunity rate | single share | strikeout ratio | r | cluster |
|----|----|----|----|----|----|----|----|
| count | 29.0 | 29.000000 | 29.000000 | 29.000000 | 29.000000 | 29.000000 | 29.0 |
| mean | 2025.0 | 0.154276 | 0.104241 | 0.709000 | 0.118414 | 321.758621 | 2.0 |
| std | 0.0 | 0.028626 | 0.032756 | 0.031181 | 0.022408 | 59.550492 | 0.0 |
| min | 2025.0 | 0.098000 | 0.037000 | 0.659000 | 0.077000 | 242.000000 | 2.0 |
| 25% | 2025.0 | 0.135000 | 0.088000 | 0.691000 | 0.103000 | 270.000000 | 2.0 |
| 50% | 2025.0 | 0.155000 | 0.106000 | 0.704000 | 0.117000 | 313.000000 | 2.0 |
| 75% | 2025.0 | 0.171000 | 0.119000 | 0.732000 | 0.129000 | 367.000000 | 2.0 |
| max | 2025.0 | 0.212000 | 0.168000 | 0.782000 | 0.166000 | 465.000000 | 2.0 |

</div>

``` python
cluster_centers = pd.DataFrame(
    kmeans3.cluster_centers_,
    columns=features.columns
)

cluster_centers["cluster"] = ["Cluster 0", "Cluster 1", "Cluster 2"]

cluster_centers_long = cluster_centers.melt(
    id_vars="cluster",
    var_name="features",
    value_name="values"
)
```

``` python
heatmap = (
    ggplot(
        data=cluster_centers_long,
        mapping=aes(x="features", y="cluster", fill="values")
    )
    + geom_tile()
    + scale_fill_gradient2(
        low="blue",
        mid="white",
        high="red",
        midpoint=0,
        na_value="grey"
    )
    + theme_bw()
    + theme(
        panel_grid_major=element_blank(),
        panel_grid_minor=element_blank(),
        panel_border=element_blank(),
        panel_background=element_blank(),
    )
    + labs(
        x="Features",
        y="Cluster",
        title="Cluster Centers (Scaled)",
        subtitle="Blue = Below Average, Red = Above Average",
        fill="Z-Score"
    )
)

heatmap
```

<img
src="SoftballProjectPrework_files/figure-commonmark/cell-64-output-1.png"
width="640" height="480" />

When utliizing a heatmap to visualize the clusters in one graph, the
three specific offensive styles immediately become apparent. Cluster
zero is a traditional speed offense with low isolated power, a high
stolen base opportunity rate, high singles share, and low strikeout
rate. These teams focus on stolen bases and speed to create runs.
Cluster one is a traditional power offense with high isolated power, low
stolen base opportunity rate, lower singles share, and high strikeout
ratio. These teams focus on extra base hits to create runs while
sacrificing slightly higher strikeout rates. Cluster two is a
traditional contact offense with low isolated power, low stolen base
opportunity rate, high singles share, and low strikeout ratio. These
teams aim to score runs by consistently putting the ball in play and
putting pressure on the defense.

``` python
cluster0['team']
```

    54               Alabama
    1358        Grand Canyon
    1659         Jackson St.
    1916             Liberty
    2680        Northwestern
    2785        Oklahoma St.
    2827              Oregon
    3491    Southeastern La.
    3793          Texas Tech
    4134         USC Upstate
    Name: team, dtype: str

``` python
cluster1['team']
```

    177             Arkansas
    208               Auburn
    320           Binghamton
    546           California
    704              Clemson
    732     Coastal Carolina
    1140             Florida
    1168         Florida St.
    1582             Indiana
    2080              Marist
    2187          Miami (OH)
    2274     Mississippi St.
    2473            Nebraska
    2752            Ohio St.
    2770            Oklahoma
    2813               Omaha
    3085       Robert Morris
    3610            Stanford
    3682           Tennessee
    3732               Texas
    3971                UCLA
    3985               UConn
    4286            Virginia
    4304       Virginia Tech
    4337          Washington
    Name: team, dtype: str

``` python
cluster2['team']
```

    131              Arizona
    145          Arizona St.
    288              Belmont
    368            Boston U.
    419                Brown
    959                 Duke
    1003        Eastern Ill.
    1040                Elon
    1126       Fla. Atlantic
    1301             Georgia
    1329        Georgia Tech
    1505              Howard
    1779            Kentucky
    1834                 LSU
    2166              Mercer
    2201            Michigan
    2580      North Carolina
    2624       North Florida
    2799            Ole Miss
    3166       Saint Francis
    3209         Saint Louis
    3294       San Diego St.
    3322         Santa Clara
    3405      South Carolina
    3461          South Fla.
    3746           Texas A&M
    3941    UC Santa Barbara
    3957                 UCF
    4352           Weber St.
    Name: team, dtype: str

When analyzing the specific teams that are in each cluster, I took a
subset of the teams in the ACC who made the NCAA softball tournament in
2025. This included Florida State, Clemson, Duke, California, Georgia
Tech, North Carolina, Stanford, Virginia, and Virginia Tech. Six of
these teams fell into the “power” bucket and three fell into the
“contact” bucket. None of the ACC teams in the 2025 NCAA tournament were
offensively focused on “speed”.

## Discussion

### SHAP

In the SHAP plot of the XGBoost model, the most important features were
slugging percentage, plate appearances, strikeouts, stolen bases,
on-base percentage, home runs, sacrifice flies, doubles, and singles.
The beeswarm plot shows an interesting finding that a high proportion of
singles offensively actually has a negative impact on run generation.
This happens because a higher proportion of singles leads to fewer
extra-base hits and therefore fewer runs scored. Everything else follows
an expected pattern. Higher slugging percentage, plate appearances,
stolen bases, on-base percentage, home runs, sacrifice flies, and
doubles all increased runs, while higher strikeout values decreased
runs. Another important takeaway is that higher values of sacrifice hits
(bunts) decreased the number of runs scored. A lot of softball programs
prioritize bunting, so this is something teams should limit to maximize
their run generation.

### Clustering

For clustering, the groups of teams that the k-means method pulled out
stood out clearly. After analyzing each cluster, it was notable how well
it separated teams based on speed, power, and contact. The majority of
tournament teams for 2025 fell into the “power” or “contact” buckets. As
the number of runs scored continues to increase, a power-focused offense
will be necessary to compete over the coming years.

### Limitations

This model is limited due to the changing nature of collegiate
athletics. The transfer portal, NIL, conference realignment, and stadium
dimensions all play a role in run generation and can’t be accounted for
in the model.

### Future Work

In terms of future work and changes, I would make a few adjustments to
this project. First, I would like a way to verify that the statistics
from the data pulled match actual box scores. There were some
inconsistencies in my exploratory data analysis that I would like more
clarification on by either doing more analysis or reaching out to the
creator of the dataset. Second, I would like to add in variables such as
ground outs, fly outs, and line drives across all games to understand
how these variables impact run generation. I would also like to drop
plate appearances, as the commonsense explanation that coming up to the
plate more leads to more runs generated has no true actionable impact
for a coaching staff. Finally, an interesting next step would be
grouping teams and comparing these metrics by conference across years.
This would show if conferences should target different factors to
maximize run-scoring potential at a granular level, as well as how
offensive styles have shifted over the past few years.
