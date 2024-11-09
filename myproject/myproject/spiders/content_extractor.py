import scrapy
import json
from typing import List

class ContentExtractorSpider(scrapy.Spider):
    name = "content_extractor"
    custom_settings = {
        'DOWNLOAD_DELAY': 1,
        'ROBOTSTXT_OBEY': False,
        'RETRY_TIMES': 2,
        'LOG_LEVEL': 'DEBUG',
        'DUPEFILTER_CLASS': 'scrapy.dupefilters.BaseDupeFilter',
    }

    def __init__(self, urls_file,output_file, *args, **kwargs):
        super(ContentExtractorSpider, self).__init__(*args, **kwargs)
        with open(urls_file, 'r') as f:
            data = json.load(f)    
            if isinstance(data, list) and all('url' in item for item in data):
                self.start_urls = [item['url'] for item in data]
            elif isinstance(data, list) and all(isinstance(item, str) for item in data):
                self.start_urls = data
            else:
                raise ValueError("urls_file must contain a list of URLs or a list of dictionaries with 'url' keys")
            
        self.custom_settings = {
            'FEEDS': {
                output_file: {
                    'format': 'json',
                    'encoding': 'utf8',
                },
            },
            'LOG_LEVEL': 'INFO',  
        }



    def start_requests(self):
        for url in self.start_urls:
            yield scrapy.Request(url=url, callback=self.parse, errback=self.errback)

    def parse(self, response):
        text_content = []
        selectors = ['p', 'div', 'span', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'table', 'li', 'th', 'td']
        for selector in selectors:
            elements = response.css(f'{selector}::text').getall()
            text_content.extend([text.strip() for text in elements if text.strip()])

        combined_text = ' '.join(text_content)

        yield {
            'url': response.url,
            'content': combined_text
        }

    def errback(self, failure):
        self.logger.error(f'Request failed: {failure.request.url}')
        yield {
            'url': failure.request.url,
            'content': f'Error: Failed to fetch content - {str(failure.value)}'
        }
