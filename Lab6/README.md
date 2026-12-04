# E-Commerce Lab 6: Item-Item Collaborative Filtering

Single-file C++17 implementation of item-to-item collaborative filtering with adjusted cosine similarity, separated into an **Offline phase** (user means, centering, and $n \times n$ similarity matrix $S$) and an **Online phase** (reading only the row of $i_c$ in $S$ to predict $\hat{r}_{u_c, i_c}$ plus top-3 recommendations).

## Build and Run

Run from the `Lab6` directory.

Windows PowerShell:
```powershell
g++ -std=c++17 -Wall -Wextra -Wpedantic -O2 main.cpp -o lab6.exe
.\lab6.exe tests\01_example.csv Alice Headset 2
```

Linux / macOS:
```bash
g++ -std=c++17 -Wall -Wextra -Wpedantic -O2 main.cpp -o lab6
./lab6 tests/01_example.csv Alice Headset 2
```

### Usage
```text
lab6 <ratings.csv> <user> <item> <K> [--full]
```
- `<ratings.csv>`: CSV matrix where column 1 is the user name, remaining columns are item names, and empty cells mean not rated. Valid ratings are finite numbers in `[1, 5]`.
- `<user>`: target user $u_c$.
- `<item>`: target item $i_c$.
- `<K>`: positive integer number of neighbours.
- `--full`: optional flag to print all user means, the entire similarity matrix $S$, and all rated neighbours even on large datasets ($m > 25$ or $n > 15$).

## Implementation Notes

- **Offline phase**: computes user means $\bar{r}_u$, centers rated cells ($\tilde{r}_{ui} = r_{ui} - \bar{r}_u$, empty $\to 0$), and accumulates upper-triangular item dot products over sparse per-user rated lists in $O(\sum_u d_u^2 + n^2)$ time (exact same result as $O(n^2 m)$ dense cosine similarity, running in ~140 ms on 10,000 users × 1,000 items).
- **Online phase**: reads only row $i_c$ of $S$, filters items rated by $u_c$ with $S_{i_c j} > 0$, selects the top $K$ via `std::partial_sort`, and computes:
  $$\hat{r}_{u_c, i_c} = \frac{\sum_{j \in N} S_{i_c j} r_{u_c j}}{\sum_{j \in N} |S_{i_c j}|}$$
- **Bonus**: predicts every item $u_c$ has not rated and prints the top-3 recommendations.

## Special Cases Handled

| Case | Behavior |
| --- | --- |
| $u_c$ already rated $i_c$ | Reports actual rating $r_{u_c, i_c}$ ("no prediction needed"); still prints top-3 for unrated items |
| Cold-start user (all empty row or unknown user) | Falls back to item mean of $i_c$ (or global mean if $i_c$ is also unrated) |
| Cold-start item (all empty column or unknown item) | Centered vector is $\mathbf{0}$, similarities are `0.00`; falls back to $\bar{r}_{u_c}$ (or global mean) |
| Zero centered vector item (e.g. only rated by constant rater) | Norm is 0, no division by zero / NaN, similarities are `0.00`; falls back to $\bar{r}_{u_c}$ |
| Fewer than $K$ positive neighbours | Uses all available positive neighbours and prints a note |
| No positive neighbours ($N = \emptyset$) | Falls back to $\bar{r}_{u_c}$ |
| Invalid ratings (non-numeric, outside `[1..5]`) or column mismatch | Reports all offending cells/rows to `stderr` and exits with code `1` |
| Empty CSV or header-only CSV | Reports error to `stderr` and exits with code `1` |

## Test Cases

| Dataset | Command (from `Lab6/`) | Expected Result |
| --- | --- | --- |
| `tests/01_example.csv` | `.\lab6.exe tests\01_example.csv Alice Headset 2` | $S_{\text{Headset},\text{Laptop}} \approx 0.71$, $S_{\text{Headset},\text{Monitor}} \approx 0.43$, $\hat{r} \approx 4.62$ |
| `tests/01_example.csv` (already rated) | `.\lab6.exe tests\01_example.csv Alice Laptop 2` | Already rated (`5.00`); top-3 recommends `Headset` (`4.62`) |
| `tests/01_example.csv` ($|N| < K$) | `.\lab6.exe tests\01_example.csv Alice Headset 5` | Uses 2 positive neighbours (`Laptop`, `Monitor`), $\hat{r} \approx 4.62$ |
| `tests/02_cold_start_user.csv` | `.\lab6.exe tests\02_cold_start_user.csv Frank Headset 2` | Cold-start user $\to$ item mean (`3.25`) |
| `tests/03_cold_start_item.csv` | `.\lab6.exe tests\03_cold_start_item.csv Alice Webcam 2` | Cold-start item $\to$ user mean (`4.00`) |
| `tests/04_zero_vector_item.csv` | `.\lab6.exe tests\04_zero_vector_item.csv Alice Charger 2` | Zero centered vector (no NaN) $\to$ user mean (`4.00`) |
| `tests/05_no_positive_neighbour.csv` | `.\lab6.exe tests\05_no_positive_neighbour.csv Alice Headset 2` | No positive neighbours ($S < 0$) $\to$ user mean (`3.50`) |
| `tests/06_invalid_values.csv` | `.\lab6.exe tests\06_invalid_values.csv Alice Headset 2` | Reports all 5 errors (`abc`, `7`, `-1`, `0`, 7 cols), exit code `1` |
| `tests/07_empty.csv` | `.\lab6.exe tests\07_empty.csv Alice Headset 2` | Empty CSV error, exit code `1` |
| `tests/08_header_only.csv` | `.\lab6.exe tests\08_header_only.csv Alice Headset 2` | Header-only error, exit code `1` |
| `09_users1000_items100.csv` | `.\lab6.exe ..\.scratch\Lab6\lab6_data\09_users1000_items100.csv U00001 I0001 5` | $\hat{r} = 4.00$; offline ~1 ms, online ~0.03 ms |
| `10_users10000_items1000.csv` | `.\lab6.exe ..\.scratch\Lab6\lab6_data\10_users10000_items1000.csv U00001 I0001 10` | $\hat{r} = 3.03$; offline ~140 ms, online ~0.06 ms |

## Quick Answers ("Be ready to answer")

1. **Why is the Headset predicted above Alice's average of 4?**
   Because Headset is most strongly correlated with Laptop ($S = 0.71$), which Alice rated **5** (above her average of 4), and secondarily with Monitor ($S = 0.43$), which Alice rated **4**. The positive weighted average pulls the prediction up toward 5 ($\approx 4.62$).
2. **Why subtract each user's mean?**
   Different users have different rating scales (generous vs. tough raters). Centering removes user bias so a tough rater's 3 (above their average of 2.4) is treated as positive sentiment, comparable to a generous rater's 5 (above their average of 4.0).
3. **Why are the Mouse and the Keyboard left out?**
   Both have **negative** similarities with Headset ($-0.85$ and $-0.76$), meaning people who liked Mouse/Keyboard tended to dislike Headset. Including negatively correlated items in a direct weighted average of ratings would distort the prediction (and the online algorithm explicitly keeps only $S_{i_c j} > 0$).
4. **Why did Amazon choose item-item and not user-user similarity?**
   - **Scale**: Amazon has far more users ($m$, tens/hundreds of millions) than items ($n$, millions), so an $n \times n$ item similarity matrix is vastly smaller and cheaper to build than an $m \times m$ user similarity matrix.
   - **Stability**: An item's average taste profile changes slowly once it has many ratings, so $S$ can be precomputed offline (e.g., nightly), whereas an individual user's vector changes on every single purchase/rating, making user-user similarity go stale quickly.
   - **Online speed**: Looking up row $i_c$ in precomputed $S$ takes at most $O(n \log n)$ (or $O(d \log K)$ where $d$ is items rated by $u_c$) — fast enough for every page view.
