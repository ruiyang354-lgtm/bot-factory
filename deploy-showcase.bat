@echo off
cd /d E:\bot-factory
set HTTP_PROXY=http://127.0.0.1:7897
set HTTPS_PROXY=http://127.0.0.1:7897

echo ========================================
echo   Bot Factory — Deploy Showcase
echo ========================================
echo.

echo [1/4] Setting repo to Public...
"C:\Program Files\GitHub CLI\gh.exe" repo edit ruiyang354-lgtm/bot-factory --visibility public
if %errorlevel% neq 0 (echo WARNING: Could not set public, continuing...)
echo.

echo [2/4] Committing showcase page...
git add docs/ deploy-showcase.bat
git commit -m "Add static showcase page for GitHub Pages

- docs/index.html: 8-section product showcase with simulated chat
- Replaces live API iframe with interactive demo conversations
- Contact info pre-filled, ready for portfolio display

Co-Authored-By: Claude <noreply@anthropic.com>"
if %errorlevel% neq 0 (echo WARNING: Commit skipped (maybe no changes))
echo.

echo [3/4] Pushing to GitHub...
git push origin master
if %errorlevel% neq 0 (echo ERROR: Push failed! && pause && exit /b 1)
echo.

echo [4/4] Enabling GitHub Pages from /docs...
"C:\Program Files\GitHub CLI\gh.exe" api repos/ruiyang354-lgtm/bot-factory/pages -X POST -f "source[branch]=master" -f "source[path]=/docs" 2>&1
echo.
echo ========================================
echo   DONE! Visit:
echo   https://ruiyang354-lgtm.github.io/bot-factory/
echo ========================================
echo.
pause
