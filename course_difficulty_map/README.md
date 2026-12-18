# Course Difficulty Map

Groups courses into Easy, Intermediate and Hard levels (from workload and pass rate), then
recommends a low-risk semester and scores any timetable. Two versions are included:
a Python script and a self-contained web page. 

## What is in this folder

| File | Purpose |
|---|---|
| `course_difficulty_map_rw.py` | Main Python program: load data, cluster, risk score, recommendation, plots |
| `course-difficulty-map.html` | Web version (no install). Supports CSV upload, Required/Avoid courses, credit range |
| `courses_synthetic.csv` | Sample data (synthetic, not real university data) |
| `PNGS and CSVS`| They will be produced after running PY file |

## Requirements
- Python 3.9 or newer
- A web browser 

## Install
```
 pip install pandas numpy scikit-learn matplotlib 
```
Other libraries are provided within the py file

## Run the Python program

The file could be opened and directly run if all libraries and requirements are met. It would produce PNG and CSV files directly onto the folder. 

## Run the benchmark
You can test benchmark bu running the file itself. In main function, these functions are already put benchmark(), test() 
It would run 40,200,1000,4000 courses to show you how different is time consumption depending on amount of courses. Also, it would provide silhouette score to show how clear are the gaps between groups. 

## Run the web version
Double-click `course-difficulty-map.html`. No installation or internet is needed (without
internet it uses a default font). Use "Choose CSV file" to load your own data; the file
stays in your browser. Required columns: `course, weekly_hours, pass_rate`.

## How it works 
1. Features are standardized so hours and pass rate count equally.
2. K-means (k = 3) groups similar courses; groups are ranked by average (hours - pass rate)
   and named Easy, Intermediate, Hard.
3. Semester risk = 2*(hours/45) + 0.8*(hard courses) + 0.6*(exam clashes) + 0.3*(labs)
   + 3*(average fail rate).
4. The recommended semester is the lowest-risk set found by random search that includes all
   three difficulty levels.

## Running

```
python -m pip install pandas numpy scikit-learn matplotlib
```
Make sure to get inside the folder:
``` 
cd course_difficulty_map
```
Run by this command on terminal or by pressing run button on VS code, if libraries are there, it should run smoothly:
```
py course_difficulty_map_rw.py
```

## Notes and limitations
- The included data is **synthetic**. To test, it is better to use real data, so it would prove that the project is working.
- The semester search is random sampling, so it is not guaranteed to find the single best semester, only best within limited number of iterations.
- The risk weights are chosen by hand, so it would conflict with real risk since eveyrone has different characteristics that cannoe be captured as for now.

## Troubleshooting
- `No module named 'matplotlib'` (or pandas, sklearn): run the install command above.
- Run the script from the extracted folder, not from inside the zip.
