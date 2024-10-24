import scrapy
import json
from w3lib.html import remove_tags
from typing import List

class ContentExtractorSpider(scrapy.Spider):
    name = "content_extractor"
    custom_settings = {
        'DOWNLOAD_DELAY': 1,
        'ROBOTSTXT_OBEY': False,
        'RETRY_TIMES': 2,
        'FEEDS': {
            '%(output_file)s': {
                'format': 'json',
                'encoding': 'utf8',
                'indent': 2,
                'overwrite': True
            }
        },
        'LOG_LEVEL': 'DEBUG',
        'DUPEFILTER_CLASS': 'scrapy.dupefilters.BaseDupeFilter',
    }

    def __init__(self, urls: List[str], output_file: str, *args, **kwargs):
        super(ContentExtractorSpider, self).__init__(*args, **kwargs)
        self.start_urls = urls
        self.output_file = output_file

    def start_requests(self):
        for url in self.start_urls:
            yield scrapy.Request(url=url, callback=self.parse, errback=self.errback)

    def parse(self, response):
        text_content = []
        for selector in ['p', 'div', 'span', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'table', 'li', 'th', 'td']:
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
