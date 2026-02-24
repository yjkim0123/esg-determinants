"""
Scrape ESG ratings from KRX ESG Portal using Selenium/CDP
Since the data is loaded via JavaScript, we use the browser directly.
This script generates a JavaScript snippet to extract all pages.
"""

# We'll use a simpler approach: extract data from the browser via JavaScript
# Run this JS in the browser console to collect all data

JS_SCRAPER = """
async function scrapeAllESG(year) {
    // Change year
    const yearSelect = document.querySelector('select[name="sch_eval_yyyy"]') || 
                       document.querySelectorAll('select')[1];
    
    // Find all data by clicking through pages
    const allData = [];
    let page = 1;
    const maxPages = 80; // safety limit
    
    while (page <= maxPages) {
        // Wait for table to load
        await new Promise(r => setTimeout(r, 500));
        
        // Extract current page data
        const rows = document.querySelectorAll('.CI-GRID-BODY-TABLE-WRAP table tbody tr');
        if (rows.length === 0) break;
        
        rows.forEach(row => {
            const cells = row.querySelectorAll('td');
            if (cells.length >= 5) {
                const company = cells[0].querySelector('a')?.textContent?.trim() || cells[0].textContent.trim().split('\\n')[0];
                const getText = (cell) => {
                    const text = cell.textContent.trim();
                    const parts = text.split('\\n').map(s => s.trim()).filter(s => s);
                    return parts[parts.length - 1] || '-';
                };
                
                allData.push({
                    company: company,
                    kcgs_total: getText(cells[1]),
                    kcgs_e: getText(cells[2]),
                    kcgs_s: getText(cells[3]),
                    kcgs_g: getText(cells[4]),
                    year: year
                });
            }
        });
        
        // Try to go to next page
        const pageLinks = document.querySelectorAll('.CI-GRID-PAGING a');
        let nextFound = false;
        for (const link of pageLinks) {
            if (link.textContent.trim() === String(page + 1)) {
                link.click();
                nextFound = true;
                break;
            }
        }
        
        // If next page link not found, try ">" button
        if (!nextFound) {
            const nextBtn = Array.from(pageLinks).find(a => a.textContent.trim() === '>');
            if (nextBtn) {
                nextBtn.click();
                // After clicking >, wait and find the page number
                await new Promise(r => setTimeout(r, 500));
                const newPageLinks = document.querySelectorAll('.CI-GRID-PAGING a');
                const targetLink = Array.from(newPageLinks).find(a => a.textContent.trim() === String(page + 1));
                if (targetLink) {
                    targetLink.click();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        
        page++;
    }
    
    return allData;
}
"""

print("This script provides the JS to run in the browser.")
print("Use the browser tool to evaluate the JavaScript.")
print(JS_SCRAPER)
