# Data

Input files in this folder:

```
data/PFAS_membrane_rejection_DB.xlsx     the database (included; same file as the Supplementary material)
data/es6c02287_si_002.xlsx               optional, not included: supporting dataset of Tomsovic et al. (2026);
                                         download it from the supporting information of that article and place it here
```

Alternatively, set the environment variables `PFAS_DB` and `TOMSOVIC_SI` to the full paths of the files.

The database has three sheets: Studies (references), Records (one row per PFAS, membrane and condition) and Columns
(column descriptions and dataset notes). The scripts read the sheets Records and Studies.

The database combines the dataset of Tomsovic et al. (Environ. Sci. Technol. 2026, 60(18), 13711-13723,
doi:10.1021/acs.est.6c02287; CC BY 4.0), re-checked against the original papers, with newly curated studies. The file
es6c02287_si_002.xlsx is the supporting dataset of that paper (sheet PFAS_literature_dataset_2b); it is used only for
the comparison in Section 3.1 of the manuscript (step 13), through the column tomsovic_si_row of the Records sheet.
