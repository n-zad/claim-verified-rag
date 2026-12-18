"""Source collection: page cleaning, link discovery, raw preservation, Docling conversion.

No network or Docling models: requests and the converter are doubles.
"""

import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fixtures import docling_document, temporary_workspace

from msai_qa import collection, utils


class FakeConverter:
    """Stands in for docling's DocumentConverter; records what it was asked to convert."""

    def __init__(self, check=None):
        self.inputs = []
        self.check = check

    def convert(self, path, raises_on_error=True):
        from docling.datamodel.base_models import ConversionStatus
        self.inputs.append(Path(path))
        if self.check:
            self.check(Path(path))
        return SimpleNamespace(status=ConversionStatus.SUCCESS,
                               document=docling_document('Converted content', 'Converted text.'))


class PreprocessTests(unittest.TestCase):
    def test_body_fallback_keeps_content_without_nesting_body_tags(self):
        cleaned, rows = collection.preprocess_html(
            b'<html><body><nav><a href="/home">Home</a></nav>'
            b'<h1>Requirements</h1><p>Six units.</p>'
            b'<a href="policy">Policy</a><footer>Footer text</footer></body></html>',
            'https://www.sjsu.edu/program/',
        )
        self.assertEqual(cleaned.count('<body>'), 1)
        self.assertIn('Six units.', cleaned)
        self.assertNotIn('Footer text', cleaned)
        self.assertEqual(rows[1]['location'], 'main content')
        self.assertEqual(rows[1]['url'], 'https://www.sjsu.edu/program/policy')

    def test_link_regions_nested_navigation_and_readable_labels(self):
        payload = b'''<html><head><title>Program</title><base href="/degrees/"></head>
          <body><nav><a href="/home">Home</a></nav>
          <main><h1>Requirements</h1><p>Complete <b>six units</b>.</p>
          <a href="policy?year=2026#units">Read <strong>unit rules</strong></a>
          <a href="policy?year=2026#units">Read <strong>unit rules</strong></a>
          <a href="//catalog.sjsu.edu/program">Catalog</a>
          <a href="#exceptions" aria-label="Exceptions"></a>
          <a href="mailto:advisor@sjsu.edu">Email</a><a href="#">Placeholder</a>
          <a href="javascript:void(0)">Toggle</a>
          <nav id="sjsu-localnav"><a href="policy?year=2026#units">Read unit rules</a></nav>
          <aside><nav><a href="/contact"><img alt="Contact advisor"></a></nav></aside>
          <script>unwanted_script()</script></main>
          <footer><nav><a href="/privacy">Privacy</a></nav></footer></body></html>'''
        cleaned, rows = collection.preprocess_html(payload, 'https://www.sjsu.edu/redirected/')
        self.assertEqual(len(rows), 7)
        by_label = {row['label']: row for row in rows}
        self.assertEqual(by_label['Home']['location'], 'navigation')
        self.assertEqual(by_label['Contact advisor']['location'], 'sidebar')
        self.assertEqual(by_label['Privacy']['location'], 'footer')
        self.assertEqual(by_label['Catalog']['url'], 'https://catalog.sjsu.edu/program')
        policy = [row for row in rows if row['label'] == 'Read unit rules']
        self.assertEqual({row['location'] for row in policy}, {'main content', 'sidebar'})
        self.assertTrue(all(row['url'] == 'https://www.sjsu.edu/degrees/policy?year=2026#units'
                            for row in policy))
        self.assertEqual(by_label['Exceptions']['url'], 'https://www.sjsu.edu/degrees/#exceptions')
        self.assertTrue(all(row['source_page'] == 'https://www.sjsu.edu/redirected/' for row in rows))
        self.assertIn('six units', cleaned)
        self.assertIn('https://www.sjsu.edu/degrees/policy?year=2026#units', cleaned)
        for unwanted in ('<nav', '<aside', '<footer', 'unwanted_script', 'Privacy', 'Contact advisor'):
            self.assertNotIn(unwanted, cleaned)

    def test_incomplete_fetch_leaves_existing_raw_file_untouched(self):
        with temporary_workspace() as root:
            raw = root / 'page.html'
            raw.write_bytes(b'Original document')
            source = {'url': 'https://www.sjsu.edu/page', 'raw_path': 'page.html'}
            for status, content in [(202, b'Pending'), (200, b'  ')]:
                response = Mock(status_code=status, content=content)
                with patch('requests.get', return_value=response), self.assertRaises(ValueError):
                    collection.fetch_html(source, root)
                self.assertEqual(raw.read_bytes(), b'Original document')


class CollectTests(unittest.TestCase):
    HTML = ('<html><body><nav><a href="/other">Other</a></nav><main><h1>Café</h1>'
            '<a href="rules">Rules</a></main></body></html>').encode()
    PDF = b'%PDF-1.7\nSupplied PDF fixture; conversion is mocked.'

    def dataset(self, root):
        (root / 'raw').mkdir()
        (root / 'raw/catalog.pdf').write_bytes(self.PDF)
        sources = [
            {'title': 'Page', 'slug': 'page', 'desc': 'Test page', 'format': 'html',
             'raw_path': 'raw/page.html', 'url': 'https://www.sjsu.edu/start'},
            {'title': 'Catalog', 'slug': 'catalog', 'desc': 'Supplied PDF', 'format': 'pdf',
             'raw_path': 'raw/catalog.pdf', 'url': 'https://catalog.sjsu.edu/entry.php'},
        ]
        manifest = json.dumps(sources).encode()
        (root / 'sources.json').write_bytes(manifest)
        return sources, manifest

    def test_full_run_preserves_originals_converts_cleaned_html_and_writes_discovery(self):
        response = Mock(status_code=200, content=self.HTML, url='https://www.sjsu.edu/final/')

        with temporary_workspace() as root:
            sources, manifest = self.dataset(root)

            def check(path):
                if path.suffix == '.html':
                    self.assertNotEqual(path, root / 'raw/page.html')
                    cleaned = path.read_text(encoding='utf-8')
                    self.assertIn('Café', cleaned)
                    self.assertNotIn('<nav', cleaned)
                    self.assertIn('https://www.sjsu.edu/final/rules', cleaned)
                else:
                    self.assertEqual(path.read_bytes(), self.PDF)

            converter = FakeConverter(check)
            with patch('tempfile.TemporaryDirectory', side_effect=temporary_workspace), \
                    patch('requests.get', return_value=response) as get:
                outputs, discovery = collection.collect(root, converter=converter, log=lambda *a: None)

            get.assert_called_once_with(sources[0]['url'], timeout=30)
            self.assertEqual((root / 'raw/page.html').read_bytes(), self.HTML)
            self.assertEqual((root / 'raw/catalog.pdf').read_bytes(), self.PDF)
            self.assertEqual((root / 'sources.json').read_bytes(), manifest)
            self.assertEqual(len(converter.inputs), 2)
            self.assertFalse(converter.inputs[0].exists())  # Temporary cleaned HTML is discarded.
            self.assertEqual(utils.read_json(root / 'discovery.json'), [
                {'url': 'https://www.sjsu.edu/other', 'label': 'Other',
                 'location': 'navigation', 'source_page': response.url},
                {'url': 'https://www.sjsu.edu/final/rules', 'label': 'Rules',
                 'location': 'main content', 'source_page': response.url},
            ])
            self.assertEqual(discovery, utils.read_json(root / 'discovery.json'))
            self.assertEqual({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}, {
                'sources.json', 'discovery.json', 'raw/page.html', 'raw/catalog.pdf',
                'processed/page.json', 'processed/catalog.json',
            })
            self.assertEqual([p.name for p in outputs], ['page.json', 'catalog.json'])
            from msai_qa.corpus import load_docling
            self.assertIn('Converted text.', load_docling(outputs[0]).export_to_markdown())

    def test_partial_run_keeps_discovery_and_no_fetch_reuses_raw_html(self):
        with temporary_workspace() as root:
            self.dataset(root)
            (root / 'raw/page.html').write_bytes(self.HTML)
            (root / 'discovery.json').write_text('["kept"]', encoding='utf-8')
            converter = FakeConverter()
            with patch('tempfile.TemporaryDirectory', side_effect=temporary_workspace), \
                    patch('requests.get') as get:
                outputs, discovery = collection.collect(root, slugs=['page'], fetch=False,
                                                        converter=converter, log=lambda *a: None)
                get.assert_not_called()
            self.assertEqual([p.name for p in outputs], ['page.json'])
            self.assertEqual(discovery[1]['url'], 'https://www.sjsu.edu/rules')  # Listed URL as base.
            self.assertEqual((root / 'discovery.json').read_text(encoding='utf-8'), '["kept"]')
            with self.assertRaisesRegex(ValueError, 'Unknown source slugs'):
                collection.collect(root, slugs=['missing'], converter=converter)

    def test_missing_pdf_and_failed_conversion_stop_the_run(self):
        from docling.datamodel.base_models import ConversionStatus
        with temporary_workspace() as root:
            self.dataset(root)
            (root / 'raw/catalog.pdf').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'supplied PDF'):
                collection.collect(root, slugs=['catalog'], converter=FakeConverter())
            (root / 'raw/catalog.pdf').write_bytes(self.PDF)
            failing = Mock()
            failing.convert.return_value = SimpleNamespace(status=ConversionStatus.FAILURE, document=None)
            with self.assertRaisesRegex(ValueError, 'could not convert'):
                collection.collect(root, slugs=['catalog'], converter=failing)
            self.assertFalse((root / 'processed/catalog.json').exists())

    def test_missing_pdf_is_downloaded_except_from_browser_only_hosts_or_without_fetch(self):
        with temporary_workspace() as root:
            sources, _ = self.dataset(root)
            policy = {'title': 'Policy', 'slug': 'policy', 'desc': 'Senate policy', 'format': 'pdf',
                      'raw_path': 'raw/policy.pdf', 'url': 'https://www.sjsu.edu/senate/docs/S15-3.pdf'}
            utils.write_json(root / 'sources.json', sources + [policy])
            with patch('requests.get', return_value=Mock(status_code=200, content=b'<html>Moved</html>')):
                with self.assertRaisesRegex(ValueError, 'No PDF document'):
                    collection.collect(root, slugs=['policy'], converter=FakeConverter(), log=lambda *a: None)
            self.assertFalse((root / 'raw/policy.pdf').exists())
            with patch('requests.get') as get:
                with self.assertRaisesRegex(FileNotFoundError, '--no-fetch'):
                    collection.collect(root, slugs=['policy'], fetch=False, converter=FakeConverter())
                get.assert_not_called()

            converter = FakeConverter()
            with patch('requests.get', return_value=Mock(status_code=200, content=self.PDF)) as get:
                outputs, _ = collection.collect(root, slugs=['policy', 'catalog'], converter=converter,
                                                log=lambda *a: None)
            get.assert_called_once_with(policy['url'], timeout=60)  # The supplied catalog PDF is kept.
            self.assertEqual((root / 'raw/policy.pdf').read_bytes(), self.PDF)
            self.assertEqual([p.name for p in outputs], ['catalog.json', 'policy.json'])

            (root / 'raw/catalog.pdf').unlink()
            with patch('requests.get') as get:
                with self.assertRaisesRegex(FileNotFoundError, 'save it from a browser'):
                    collection.collect(root, slugs=['catalog'], converter=FakeConverter())
                get.assert_not_called()

    def test_keep_going_converts_the_other_sources_and_keeps_discovery(self):
        import requests
        broken = Mock(status_code=404, content=b'', raise_for_status=Mock(side_effect=requests.HTTPError('404')))
        with temporary_workspace() as root:
            self.dataset(root)
            (root / 'discovery.json').write_text('["kept"]', encoding='utf-8')
            with patch('tempfile.TemporaryDirectory', side_effect=temporary_workspace), \
                    patch('requests.get', return_value=broken):
                with self.assertRaises(requests.HTTPError):  # By default the first failure stops the run.
                    collection.collect(root, converter=FakeConverter(), log=lambda *a: None)
                self.assertFalse((root / 'processed/catalog.json').exists())

                logged = []
                with self.assertRaises(collection.CollectionError) as caught:
                    collection.collect(root, converter=FakeConverter(), log=logged.append, keep_going=True)
                self.assertEqual(list(caught.exception.failures), ['page'])
                self.assertIn('HTTPError', caught.exception.failures['page'])
                self.assertEqual([p.name for p in caught.exception.outputs], ['catalog.json'])
                self.assertTrue((root / 'processed/catalog.json').is_file())
                self.assertEqual((root / 'discovery.json').read_text(encoding='utf-8'), '["kept"]')
                self.assertTrue(any('not rewritten' in line for line in logged))

                with patch.object(collection.paths, 'dataset_dir', return_value=root), \
                        patch.object(collection, 'new_converter', return_value=FakeConverter()), \
                        contextlib.redirect_stdout(io.StringIO()) as output, \
                        self.assertRaises(SystemExit) as exited:
                    collection.main(['--keep-going'])
                self.assertEqual(exited.exception.code, 1)
                self.assertIn('1 of 2 source(s) failed', output.getvalue())

    def test_requests_to_one_host_are_spaced_and_catalog_html_is_never_fetched(self):
        with patch.object(collection.time, 'monotonic', side_effect=[100, 100, 100.25, 101, 101, 101]), \
                patch.object(collection.time, 'sleep') as sleep:
            throttle = collection.Throttle(1.0)
            throttle.wait('https://www.sjsu.edu/a')
            throttle.wait('https://www.sjsu.edu/b')  # 0.25 s later: waits the rest of the second.
            throttle.wait('https://other.example/c')  # Another host does not wait.
        sleep.assert_called_once_with(0.75)

        response = Mock(status_code=200, content=self.HTML, url='https://www.sjsu.edu/start')
        with temporary_workspace() as root:
            sources, _ = self.dataset(root)
            extra = [{**sources[0], 'slug': 'second', 'raw_path': 'raw/second.html',
                      'url': 'https://www.sjsu.edu/second'},
                     {**sources[0], 'slug': 'grading', 'raw_path': 'raw/grading.html',
                      'url': 'https://catalog.sjsu.edu/content.php?catoid=23&navoid=9'}]
            utils.write_json(root / 'sources.json', sources + extra)
            (root / 'raw/grading.html').write_bytes(self.HTML)  # Saved from a browser.
            with patch('tempfile.TemporaryDirectory', side_effect=temporary_workspace), \
                    patch('requests.get', return_value=response) as get, \
                    patch.object(collection.time, 'sleep') as sleep:
                outputs, _ = collection.collect(root, converter=FakeConverter(), log=lambda *a: None, delay=5)
            self.assertEqual([call.args[0] for call in get.call_args_list],
                             ['https://www.sjsu.edu/start', 'https://www.sjsu.edu/second'])
            self.assertEqual(sleep.call_count, 1)  # Between the two www.sjsu.edu pages only.
            self.assertTrue(0 < sleep.call_args.args[0] <= 5)
            self.assertEqual([p.name for p in outputs],
                             ['page.json', 'catalog.json', 'second.json', 'grading.json'])

            (root / 'raw/grading.html').unlink()
            with patch('requests.get') as get, self.assertRaisesRegex(FileNotFoundError, 'save it from a browser'):
                collection.collect(root, slugs=['grading'], converter=FakeConverter(), log=lambda *a: None)
            get.assert_not_called()


if __name__ == '__main__':
    unittest.main()
