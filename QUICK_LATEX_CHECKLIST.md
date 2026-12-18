# Quick LaTeX to PDF Conversion Checklist

## 🚀 Fast Track (5 Minutes)

### For Users Who Just Want the PDF:

#### Step 1: Install MiKTeX (First Time Only)
- Download: https://miktex.org/download
- Run installer, accept all defaults
- Takes ~5-10 minutes

#### Step 2: Compile the Paper
Open PowerShell in project folder:
```powershell
cd .
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
```

#### Step 3: View PDF
```powershell
Invoke-Item journal_paper.pdf
```

**Done!** ✓ Your journal paper PDF is ready.

---

## 📋 Pre-Compilation Checklist

- [ ] `journal_paper.tex` exists in project directory
- [ ] MiKTeX installed and working (`pdflatex --version` runs)
- [ ] All file names are correct (case-sensitive on some systems)
- [ ] Run commands from the project root.

---

## ⚠️ If Compilation Fails

### Error: "sn-jnl.cls not found"
```
Solution: Download from https://www.springer.com/gp/authors-editors/
Extract and copy sn-jnl.cls to your project directory
```

### Error: "Package X not found"
```
Solution: MiKTeX will prompt to install. Click "Yes" when prompted.
Or run: tlmgr update --all (if using TeX Live)
```

### Error: "pdflatex not found"
```
Solution: MiKTeX not installed. Go to Step 1 (Install MiKTeX)
```

### Error: Tamil text showing as boxes
```
Solution: File encoding issue. Ensure UTF-8 encoding in editor.
VS Code: Bottom right corner → Select "UTF-8"
```

---

## 📊 What You're Creating

| File | Purpose | Size | Keep? |
|------|---------|------|-------|
| journal_paper.tex | Source (LaTeX) | ~100 KB | YES ✓ |
| journal_paper.pdf | Final output | 1-2 MB | YES ✓ |
| journal_paper.aux | Temp file | 20 KB | NO (delete) |
| journal_paper.log | Debug log | 50 KB | NO (delete) |

---

## ✅ Verification Steps

After compilation completes:

1. **PDF Created?**
   ```powershell
   Test-Path "journal_paper.pdf"  # Should return: True
   ```

2. **PDF Size OK?**
   ```powershell
   (Get-Item journal_paper.pdf).Length / 1MB  # Should be 1-2 MB
   ```

3. **PDF Opens?**
   - Double-click journal_paper.pdf
   - Should open in PDF viewer (Adobe Reader, Edge, etc.)
   - Should show proper title and content

4. **Page Count?**
   - Look at PDF in viewer
   - Should be 12-15 pages
   - Pages numbered at bottom

---

## 🔄 If You Need to Recompile

After modifying `journal_paper.tex`:

```powershell
# Option 1: Quick recompile (2x)
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex

# Option 2: Full recompile (3x - more thorough)
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
pdflatex -interaction=nonstopmode journal_paper.tex
```

---

## 📝 Common Modifications

### Change Title
Find this line in `journal_paper.tex`:
```latex
\title[Hallucination Detection in Tamil Language RAG]{Quantifying and Analyzing...}
```
Edit the text inside the brackets.

### Change Authors
Find this line:
```latex
\author*[1]{\fnm{Varsha} \sur{K}}\email{varsha@example.com}
```
Replace with your name and email.

### Change Affiliation
Find:
```latex
\affil*[1]{\orgdiv{Department of Computer Science and Engineering}, \orgname{Anna University}...}
```
Update institution details.

**After ANY changes**: Recompile using the commands above.

---

## 🎯 Expected Final Output

File: `journal_paper.pdf`

Contains:
- ✓ Title page with authors
- ✓ Abstract (250 words)
- ✓ 6 main sections (Introduction, Related Work, Methodology, Results, Discussion, Conclusion)
- ✓ 4 tables with proper formatting
- ✓ 13 references in numbered style
- ✓ Declarations section
- ✓ Professional layout with proper margins
- ✓ All text in Times New Roman, 12pt
- ✓ Double-spaced formatting suitable for academic review

---

## 📞 Troubleshooting by Symptom

| Symptom | Cause | Fix |
|---------|-------|-----|
| No PDF file created | Compilation error | Check .log file, read error messages |
| PDF is blank | Missing content | Ensure \begin{document} and \end{document} present |
| Weird characters | Encoding issue | Change to UTF-8 encoding |
| References show [?] | Citation format wrong | Use \cite{bib1} format |
| Very slow compilation | Large documents | Normal; be patient |
| File locked/can't modify | PDF open in viewer | Close PDF viewer, try again |

---

## 💡 Pro Tips

1. **Use notepad++ or VS Code** to edit .tex files (better than Word)
2. **Keep backups** before major edits
3. **Compile after small changes** to catch errors early
4. **Use pdflatex not latex** (older command)
5. **Run 3x compilation** to ensure all references resolve correctly

---

## 📚 Resources

- **Instant Help**: Google "LaTeX error message" + copy error text
- **Overleaf Online**: https://www.overleaf.com/ (no installation needed)
- **Springer Help**: https://www.springer.com/gp/authors-editors/journal-author

---

## Final Success Indicator

✅ **Success**: You have `journal_paper.pdf` file that opens, displays properly formatted content, and is ready for academic submission.

**Estimated time to completion**: 
- First time: 30 minutes (includes MiKTeX installation)
- Subsequent times: 5 minutes

