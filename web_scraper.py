import cloudscraper

def scrape_website(url):
    scraper = cloudscraper.create_scraper() 
    response = scraper.get(url)
    
    if response.status_code == 200:
        return response.text
    return ""