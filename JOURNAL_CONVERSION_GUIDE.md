# Journal Paper LaTeX to PDF Conversion Guide

## Complete Step-by-Step Instructions

This guide provides detailed instructions to convert the LaTeX journal paper (`journal_paper.tex`) to publication-ready PDF format.

---

## Step 1: Prerequisites Installation

### Option A: On Windows (Recommended)

#### 1.1 Install MiKTeX (Complete LaTeX Distribution)

1. Download MiKTeX from: https://miktex.org/download
2. Choose the latest stable version (e.g., MiKTeX 24.1 or newer)
3. Run the installer as Administrator
4. During installation:
   - Select "Install missing packages on-the-fly" ✓ (recommended)
   - Choose "Anyone" or "Only for me" depending on preference
   - Keep default installation folder
5. Click "Install"
6. After installation completes, MiKTeX Console will open

#### 1.2 Verify Installation

Open PowerShell and run:
```powershell
pdflatex --version
```

Expected output: `pdfLaTeX 3.141xxxxx` or similar

---

## Step 2: Install Required Bibliography Package

The journal uses Springer's bibliography style (`sn-bibliography.bst`). MiKTeX will auto-download missing packages, but you can pre-install manually:

### 2.1 Automatic Installation (Recommended)
When you first compile the document, MiKTeX will prompt to install missing packages. Click "Yes" to allow automatic installation.

### 2.2 Manual Installation (Optional)
1. Open MiKTeX Console (Start Menu → MiKTeX Console)
2. Click "Updates" tab
3. Click "Refresh" to update package list
4. Search for required packages and install if not already present

---

## Step 3: Prepare Project Directory

Navigate to your project directory and verify file structure:

```
.
├── journal_paper.tex          (Main LaTeX document)
├── sn-jnl.cls                 (Springer class file - if not present, see Note 1)
├── sn-bibliography.bst        (Bibliography style - if not present, see Note 2)
└── figures/                   (Optional: folder for figures if you add images)
    ├── fig1-architecture.pdf
    ├── fig2-results-chart.pdf
    └── fig3-hallucination-analysis.pdf
```

### Note 1: Springer Template Files
If `sn-jnl.cls` is missing, download from:
- https://www.springer.com/gp/authors-editors/journal-author/journal-author-helpdesk/publishing-ethics/14214
- Extract the template ZIP
- Copy `sn-jnl.cls` to your project directory

### Note 2: Bibliography Style File
If `sn-bibliography.bst` is missing, MiKTeX will auto-download it. If issues occur:
1. Download from Springer's template repository
2. Place in the same directory as `journal_paper.tex`

---

## Step 4: Compile LaTeX to PDF

### Method 1: Command Line (PowerShell) - RECOMMENDED

Open PowerShell in your project directory:

```powershell
cd .
```

Run the complete compilation sequence:

```powershell
# Step 1: First LaTeX pass
pdflatex -interaction=nonstopmode journal_paper.tex

# Step 2: Bibliography generation (if .bib file exists; otherwise skip)
# bibtex journal_paper

# Step 3: Second LaTeX pass (resolves cross-references)
pdflatex -interaction=nonstopmode journal_paper.tex

# Step 4: Third LaTeX pass (finalizes page numbers and citations)
pdflatex -interaction=nonstopmode journal_paper.tex
```

**Expected Output:**
- `journal_paper.pdf` (the compiled paper) ✓
- `journal_paper.aux` (auxiliary file, can be deleted)
- `journal_paper.log` (compilation log, can be deleted)
- `journal_paper.out` (outline file, can be deleted)

### Method 2: Using TeXStudio (GUI - Optional)

1. Download TeXStudio: https://www.texstudio.org/
2. Open `journal_paper.tex` in TeXStudio
3. Click "Build & View" (green play icon) or press **F5**
4. TeXStudio automatically runs required compilation passes
5. PDF opens in integrated viewer

### Method 3: Using VS Code (Optional)

1. Install LaTeX Workshop extension
2. Open `journal_paper.tex`
3. Press **Ctrl+Alt+B** to build
4. Click "View PDF" icon in preview panel

---

## Step 5: Verification

After successful compilation, verify the PDF:

```powershell
# Check if PDF was created
Test-Path ".\journal_paper.pdf"

# Get file size
Get-Item ".\journal_paper.pdf" | Select-Object Length
```

### 5.1 PDF Content Verification

Open `journal_paper.pdf` and verify:
- ✓ Title: "Quantifying and Analyzing Hallucination in Retrieval-Augmented Generation..."
- ✓ Author names appear correctly
- ✓ Abstract displays properly
- ✓ All sections are numbered (1, 2, 3, etc.)
- ✓ Tables appear correctly formatted (Table 1, 2, 3, 4)
- ✓ References are numbered [1], [2], [3], etc.
- ✓ Page numbers visible at bottom
- ✓ Margins appear professional (1-inch on all sides)
- ✓ Font is consistent (Times New Roman throughout)

---

## Step 6: Handling Common Compilation Issues

### Issue 1: "Package not found" Error

```
! LaTeX Error: File `sn-jnl.cls' not found.
```

**Solution:**
1. Download Springer template from: https://www.springer.com/gp/authors-editors/
2. Extract and copy `sn-jnl.cls` to your project directory
3. Recompile

### Issue 2: "Bibliography not showing" Error

```
! LaTeX Warning: Citation 'bib1' on page X undefined
```

**Solution:**
1. Ensure reference format is correct: `\cite{bib1}` not `\cite{1}`
2. Run bibtex if using external .bib file: `bibtex journal_paper`
3. Recompile three times: `pdflatex` → `bibtex` → `pdflatex` → `pdflatex`

### Issue 3: "Undefined control sequence" Error

```
! Undefined control sequence. \hmmmm...
```

**Solution:**
1. Check for typos in LaTeX commands
2. Ensure all packages are installed (MiKTeX auto-installs on first compilation)
3. Run: `tlmgr update --all` (if using TeX Live) or use MiKTeX Console

### Issue 4: Missing Fonts

```
! Font \TU/cmr/m/n/12 = [lmmono12] not loadable
```

**Solution:**
1. Install missing fonts via MiKTeX Console
2. Or run: `pdflatex --interaction=nonstopmode journal_paper.tex`
3. Click "Yes" when prompted to install packages

### Issue 5: File Encoding Issues (Tamil Characters Not Displaying)

Ensure the .tex file uses UTF-8 encoding:
1. Open journal_paper.tex in VS Code
2. Bottom right corner: Click "UTF-8" or set to "UTF-8 with BOM"
3. Save and recompile

---

## Step 7: Clean Up Temporary Files

After successful compilation, remove intermediate files:

```powershell
cd .

# Delete temporary compilation files
Remove-Item journal_paper.aux
Remove-Item journal_paper.log
Remove-Item journal_paper.out
Remove-Item journal_paper.toc
Remove-Item journal_paper.bbl
Remove-Item journal_paper.blg

# Keep only:
# - journal_paper.tex (source)
# - journal_paper.pdf (output)
```

---

## Step 8: Final Checklist Before Submission

- [ ] **PDF opens without errors** in Adobe Reader or any PDF viewer
- [ ] **Page count**: Document should be ~10-15 pages (including references)
- [ ] **Word count**: Main body ~3,000 words (check using pdftotext if needed)
- [ ] **Figures & Tables**: Maximum 5 total (this paper uses 4 tables)
- [ ] **Similarity check**: Run through Turnitin/Copyscape (should be <15%)
- [ ] **Author affiliations**: Correct institutions, cities, and email addresses
- [ ] **References format**: All 13 citations properly numbered [1]-[13]
- [ ] **Formatting consistency**: Fonts, spacing, margins uniform throughout
- [ ] **No broken citations**: All \cite{} commands correctly formatted
- [ ] **Metadata complete**: 
  - [ ] Title ✓
  - [ ] Authors ✓
  - [ ] Abstract (150-250 words) ✓
  - [ ] Keywords (4-6) ✓
  - [ ] Sections 1-6 ✓
  - [ ] Declarations ✓
  - [ ] References ✓

---

## Step 9: Submission Preparation

### 9.1 Export to Journal Format

Most journals accept PDF. Some require specific formats:

**For Springer:**
1. Create ZIP file: `journal_submission.zip` containing:
   - `journal_paper.pdf`
   - `journal_paper.tex`
   - `sn-jnl.cls`
   - `figures/` folder (if applicable)

**For General Submission:**
- PDF is the standard format (journal_paper.pdf)
- Do NOT include .log, .aux, or other temp files

### 9.2 Recommended Submission Checklist

Before uploading to journal system:

1. **PDF file size**: Should be <5MB
   ```powershell
   (Get-Item journal_paper.pdf).Length / 1MB  # Shows size in MB
   ```

2. **PDF page count**:
   - Expected: 12-15 pages
   - Check in Adobe Reader (bottom right corner)

3. **File name format**: `lastname_initials_journal_2024.pdf`
   - Example: `Varsha_K_Journal_2024.pdf`

4. **Run similarity detection**:
   - Turnitin: https://www.turnitin.com/
   - Copyscape: https://www.copyscape.com/
   - Target: <15% similarity (excluding references and author's own work)

---

## Step 10: Advanced Customization (Optional)

If you need to modify the paper after initial compilation:

### 10.1 Modify Title/Authors
Edit these lines in `journal_paper.tex`:
```latex
\title[Short Title]{Full Title Here}
\author*[1]{\fnm{FirstName} \sur{LastName}}\email{email@domain.com}
```

### 10.2 Add Figures
Create a `figures/` folder and add this to your paper:
```latex
\begin{figure}[h]
\centering
\includegraphics[width=0.9\textwidth]{figures/your_figure.pdf}
\caption{Your figure caption}\label{fig4}
\end{figure}
```

### 10.3 Modify Colors/Formatting
Common customizations:
```latex
% Make text red
\textcolor{red}{your text here}

% Bold text
\textbf{your text here}

% Italics
\textit{your text here}

% Code formatting
\verb+code here+
```

### 10.4 Adjust Margins
```latex
% Add after \usepackage{graphicx}
\usepackage{geometry}
\geometry{margin=1in}  % 1-inch margins all sides
```

---

## Step 11: Troubleshooting Checklist

| Problem | Solution |
|---------|----------|
| PDF not created | Check .log file for errors; verify .tex file exists |
| Pages blank/empty | Check .tex file formatting; ensure \begin{document} present |
| Tamil text appears as boxes | Ensure UTF-8 encoding; verify font support |
| References show as [?] | Run bibtex and recompile 3x |
| Figure won't display | Verify file path, supported format (.pdf, .png, .jpg) |
| Font issues | Install fonts via MiKTeX Console or update TeX distribution |
| Compilation takes >2 minutes | Normal for first pass; subsequent passes faster |

---

## Step 12: Quick Reference - Command Summary

### Minimum Compilation (Windows PowerShell)
```powershell
cd .
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
```

### With Bibtex (if using external .bib file)
```powershell
pdflatex -interaction=nonstopmode journal_paper.tex
bibtex journal_paper
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
```

### Cleanup
```powershell
Remove-Item *.aux, *.log, *.out, *.toc, *.bbl, *.blg -Force
```

---

## Final Output Verification

After following all steps, you should have:

✓ **journal_paper.pdf** - Publication-ready 12-15 page PDF
✓ **Clean formatting** - Professional appearance with proper spacing
✓ **Correct references** - All citations numbered and properly formatted
✓ **All tables visible** - 4 tables with proper captions
✓ **No errors** - PDF opens without warnings

---

## Support Resources

- **MiKTeX Help**: https://docs.miktex.org/
- **LaTeX Wikibook**: https://en.wikibooks.org/wiki/LaTeX
- **Springer Author Guidelines**: https://www.springer.com/gp/authors-editors/journal-author/journal-author-helpdesk/publishing-ethics/14214
- **Overleaf (Online Editor)**: https://www.overleaf.com/ (alternative: no installation needed)

---

## Document Statistics

After successful compilation, `journal_paper.pdf` should contain:

- **Total Pages**: 12-15
- **Sections**: 6 (Introduction, Related Work, Methodology, Results, Discussion, Conclusion)
- **Tables**: 4 (Retrieval Performance, Generation Quality, Hallucination Rates, Script Analysis)
- **References**: 13
- **Figures**: 0 (references ready for integration)
- **Word Count**: ~3,200 words (excluding references and declarations)
- **Format**: Springer sn-mathphys-num (numbered references style)
- **File Size**: Typically 1-2 MB

---

**Created**: 2026-11-14  
**For Project**: Hallucination Detection in Tamil Language RAG  
**Document**: journal_paper.tex  
**Status**: Ready for Submission

