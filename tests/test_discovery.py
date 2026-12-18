"""Offline checks for msai_qa.discovery; page fetches are mocked."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fixtures import temporary_workspace, write_docling

from msai_qa import discovery as mine


def page(title, body, nav='<nav><a href="/athletics">Athletics</a></nav>'):
    return (f'<html><head><title>{title}</title></head><body>{nav}<main>{body}</main>'
            '<footer>Footer grading policy text</footer></body></html>').encode()


class MineDiscoveryTests(unittest.TestCase):
    def test_url_variants_share_a_key_and_scope_is_limited(self):
        key = mine.normalize_url('https://www.sjsu.edu/gape/index.php')
        for variant in ('http://sjsu.edu/gape/index.php', 'https://www.sjsu.edu/gape/#top',
                        'https://www.sjsu.edu/gape/'):
            self.assertEqual(mine.normalize_url(variant), key)
        self.assertNotEqual(mine.normalize_url('https://catalog.sjsu.edu/content.php?catoid=23'),
                            mine.normalize_url('https://catalog.sjsu.edu/content.php?catoid=15'))
        hosts = mine.ALLOWED_HOSTS
        self.assertTrue(mine.in_scope('https://sjsu.edu/gape/', hosts))
        self.assertFalse(mine.in_scope('https://www.instagram.com/sjsu', hosts))
        self.assertFalse(mine.in_scope('https://www.sjsu.edu/images/banner.jpg', hosts))

    def test_program_notes(self):
        self.assertIsNone(mine.program_note('https://www.sjsu.edu/cmpe/graduate_programs/ms-ai/req.php'))
        self.assertIsNone(mine.program_note('https://www.sjsu.edu/cmpe/graduate_programs/graduate_courses.php'))
        self.assertIsNone(mine.program_note('https://www.sjsu.edu/senate/docs/S15-3.pdf'))
        self.assertTrue(mine.other_program('https://www.sjsu.edu/justicestudies/degrees/graduate/masters-js.php'))
        self.assertIsNone(mine.program_note('https://catalog.sjsu.edu/content.php?catoid=23'))
        self.assertTrue(mine.other_program('https://www.sjsu.edu/cmpe/graduate_programs/msse/req.php'))
        self.assertTrue(mine.other_program('https://www.sjsu.edu/admissions/freshman/requirements/'))
        corporate = 'https://www.sjsu.edu/ees/corporate-programs/ms-artificial-intelligence/x.php'
        self.assertFalse(mine.other_program(corporate))
        self.assertIn('corporate', mine.program_note(corporate))
        self.assertIn('catoid=15', mine.catalog_note('https://catalog.sjsu.edu/preview_program.php?catoid=15'))
        self.assertIsNone(mine.catalog_note('https://catalog.sjsu.edu/preview_program.php?catoid=23'))

    def test_extract_html_drops_page_chrome(self):
        title, text, links = mine.extract_html(
            page('Grades', '<p>Minimum grade of B.</p><a href="policy.php">Policy</a>'),
            'https://www.sjsu.edu/gape/')
        self.assertEqual(title, 'Grades')
        self.assertIn('Minimum grade of B.', text)
        self.assertNotIn('Athletics', text)
        self.assertNotIn('Footer', text)
        self.assertEqual([link['url'] for link in links], ['https://www.sjsu.edu/gape/policy.php'])

    def test_bot_challenge_blocks_host_without_caching(self):
        challenge = Mock(status_code=202, content=b'', url='https://catalog.sjsu.edu/a',
                         headers={'x-amzn-waf-action': 'challenge', 'content-type': 'text/html'})
        robots = mine.RobotFileParser()
        robots.parse([])
        with temporary_workspace() as root:
            fetcher = mine.Fetcher(Path(root) / 'cache', min_delay=0, verbose=False)
            fetcher.robots['catalog.sjsu.edu'] = robots
            with patch.object(fetcher.session, 'get', return_value=challenge) as get:
                first = fetcher.get('https://catalog.sjsu.edu/a')
                second = fetcher.get('https://catalog.sjsu.edu/b')
            self.assertTrue(first['blocked'] and second['blocked'])
            self.assertEqual(get.call_count, 1)  # the second URL is not requested
            self.assertFalse((Path(root) / 'cache').exists())
            self.assertFalse(fetcher.is_cached('https://catalog.sjsu.edu/a'))

    def test_scoring_prefers_relevant_text_and_expands_policy_terms(self):
        documents = [
            {'id': 'grading', 'text': 'Courses graded CR/NC may not be used toward the master\'s plan.'},
            {'id': 'parking', 'text': 'Parking permits are sold at the garage kiosks every semester.'},
            {'id': 'standing', 'text': 'Maintain a grade point average of 3.0 or face academic probation.'},
        ]
        queries = ['Can a course taken on a credit/no-credit basis count toward the degree?',
                   'What GPA must be maintained to remain in good academic standing?']
        best = mine.score_documents(documents, queries)
        self.assertGreater(best['grading'][0]['score'], best['parking'].get(0, {'score': 0})['score'])
        self.assertEqual(max(best, key=lambda d: best[d].get(1, {'score': 0})['score']), 'standing')
        for entry in best['grading'].values():
            self.assertLessEqual(entry['score'], 1.0)

    def test_offline_run_ranks_candidates_and_reports_coverage(self):
        pages = {
            'https://www.sjsu.edu/gape/graduate-student-guide/academic-planning/index.php': page(
                'Academic Planning', '<p>Students must maintain a grade point average of 3.0 to stay '
                'in good academic standing; otherwise academic probation applies.</p>'
                '<a href="/gape/transfer.php">Transfer credit</a>'),
            'https://www.sjsu.edu/gape/transfer.php': page(
                'Transfer', '<p>No more than six transfer units from another institution may be applied.</p>'),
            'https://www.sjsu.edu/cmpe/graduate_programs/msse/requirements.php': page(
                'MSSE', '<p>Maintain a grade point average of 3.0 in good academic standing.</p>'),
        }
        discovery = [
            {'url': 'https://www.sjsu.edu/gape/graduate-student-guide/academic-planning/index.php',
             'label': 'Academic Planning', 'location': 'main content', 'source_page': 'https://www.sjsu.edu/a/'},
            {'url': 'https://www.sjsu.edu/cmpe/graduate_programs/msse/requirements.php',
             'label': 'Program Requirements', 'location': 'main content', 'source_page': 'https://www.sjsu.edu/a/'},
            {'url': 'https://www.sjsu.edu/a/', 'label': 'Already collected', 'location': 'main content',
             'source_page': 'https://www.sjsu.edu/a/'},
            {'url': 'https://www.youtube.com/watch?v=1', 'label': 'Video', 'location': 'main content',
             'source_page': 'https://www.sjsu.edu/a/'},
        ]

        def fake_get(_, url):
            body = pages.get(url)
            if body is None:
                return {'status': 404, 'final_url': url, 'content_type': 'text/html', 'body': b''}
            return {'status': 200, 'final_url': url, 'content_type': 'text/html', 'body': body}

        with temporary_workspace() as root:
            data = Path(root) / 'data'
            (data / 'processed').mkdir(parents=True)
            (data / 'sources.json').write_text(json.dumps([{'url': 'https://www.sjsu.edu/a/index.php',
                                                            'raw_path': 'raw/a.html', 'title': 'A',
                                                            'slug': 'a', 'format': 'html'}]))
            write_docling(data / 'processed/a.json', 'A', 'The program has thirty units of coursework.')
            (data / 'discovery.json').write_text(json.dumps(discovery))
            output = data / 'candidates.json'
            args = mine.parse_args(['--dataset-dir', str(data), '--depth', '2',
                                    '--follow-threshold', '0.2', '--output', str(output)])
            with patch.object(mine.Fetcher, 'get', fake_get), \
                    patch.object(mine.Fetcher, 'crawl_delay', lambda *_: 0), \
                    contextlib.redirect_stdout(io.StringIO()):
                mine.mine(args)
                first = mine.load_candidates(output)
                mine.record_reviews(first, {'http://sjsu.edu/gape/transfer.php': ('approved', 'transfer limit')})
                mine.save_candidates(output, first)
                mine.mine(args)  # a rerun keeps the saved decision
            result = json.loads(output.read_text())

        urls = [c['url'] for c in result['candidates']]
        planning = next(c for c in result['candidates'] if 'academic-planning' in c['url'])
        self.assertIn('https://www.sjsu.edu/gape/transfer.php', urls)  # reached at depth 2
        self.assertNotIn('https://www.sjsu.edu/a/', urls)
        self.assertFalse(any('youtube' in url for url in urls))
        msse = next(c for c in result['candidates'] if 'msse' in c['url'])
        self.assertTrue(any('other program' in note for note in msse['notes']))
        self.assertLess(msse['score'], planning['score'])  # same wording, other program
        transfer = next(c for c in result['candidates'] if c['url'].endswith('transfer.php'))
        self.assertEqual(transfer['depth'], 2)
        self.assertEqual((transfer['review'], transfer['review_note']), ('approved', 'transfer limit'))
        self.assertEqual({c['review'] for c in result['candidates'] if c is not transfer}, {'pending'})
        coverage = {row['query_id']: row for row in result['query_coverage']}
        self.assertTrue(coverage[12]['candidate_improves'])
        self.assertEqual(coverage[16]['best_candidate']['url'], 'https://www.sjsu.edu/gape/transfer.php')


class ReviewTests(unittest.TestCase):
    @staticmethod
    def output():
        return {'candidates': [
            {'url': 'https://www.sjsu.edu/gape/graduation/index.php', 'title': 'Graduation | GAPE',
             'final_url': 'https://www.sjsu.edu/gape/graduation/index.php', 'content_type': 'text/html',
             'labels': ['Graduation'], 'found_on': ['https://www.sjsu.edu/gape/'], 'review': 'pending'},
            {'url': 'https://www.sjsu.edu/old.php', 'final_url': 'https://www.sjsu.edu/senate/docs/S15%203.pdf',
             'title': '', 'content_type': 'application/pdf', 'labels': ['Policy S15-3'], 'found_on': [],
             'review': 'pending'},
            {'url': 'https://www.sjsu.edu/cmpe/graduate_programs/ms-ai/req.php', 'title': 'Requirements',
             'final_url': 'https://www.sjsu.edu/cmpe/graduate_programs/ms-ai/req.php', 'content_type': 'text/html',
             'labels': [], 'found_on': [], 'review': 'pending'},
        ], 'blocked_links': [
            {'url': 'https://catalog.sjsu.edu/content.php?catoid=23&navoid=9', 'labels': ['Grading'],
             'found_on': ['https://www.sjsu.edu/gape/']},
        ]}

    def test_decisions_are_validated_then_applied_by_url(self):
        output = self.output()
        with self.assertRaises(ValueError):  # checked before anything changes
            mine.record_reviews(output, {'https://www.sjsu.edu/gape/graduation/': 'approved',
                                         'https://www.sjsu.edu/old.php': 'maybe'})
        with self.assertRaises(KeyError):
            mine.record_reviews(output, {'https://www.sjsu.edu/unknown/': 'approved'})
        self.assertEqual({c['review'] for c in output['candidates']}, {'pending'})

        changed = mine.record_reviews(output, {
            'http://sjsu.edu/gape/graduation/#top': ('approved', 'graduation rules'),
            'https://www.sjsu.edu/senate/docs/S15%203.pdf': 'rejected',  # a redirect target
            'https://catalog.sjsu.edu/content.php?catoid=23&navoid=9': 'approved'})
        self.assertEqual([item['review'] for item in changed], ['approved', 'rejected', 'approved'])
        self.assertEqual(output['candidates'][0]['review_note'], 'graduation rules')
        mine.record_reviews(output, {'https://www.sjsu.edu/gape/graduation/': 'pending'})
        self.assertNotIn('review_note', output['candidates'][0])

    def test_reviews_carry_forward_by_normalized_url(self):
        previous = self.output()
        mine.record_reviews(previous, {'https://www.sjsu.edu/gape/graduation/': ('rejected', 'dated'),
                                       'https://catalog.sjsu.edu/content.php?catoid=23&navoid=9': 'approved'})
        fresh = self.output()
        fresh['candidates'][0]['url'] = 'http://sjsu.edu/gape/graduation/'
        self.assertEqual(mine.carry_forward_reviews(fresh, previous), 2)
        self.assertEqual((fresh['candidates'][0]['review'], fresh['candidates'][0]['review_note']),
                         ('rejected', 'dated'))
        self.assertEqual(fresh['blocked_links'][0]['review'], 'approved')
        self.assertEqual(fresh['candidates'][1]['review'], 'pending')

    def test_preapproval_marks_pending_pages_only(self):
        output = self.output()
        mine.record_reviews(output, {'https://www.sjsu.edu/cmpe/graduate_programs/ms-ai/req.php': 'rejected'})
        changed = mine.preapprove(output, ['http://sjsu.edu/gape/graduation/',  # normalized match
                                           'https://www.sjsu.edu/senate/docs/S15%203.pdf',  # redirect target
                                           'https://www.sjsu.edu/cmpe/graduate_programs/ms-ai/req.php'])
        self.assertEqual(len(changed), 2)
        self.assertEqual([c['review'] for c in output['candidates']], ['pre-approved', 'pre-approved', 'rejected'])
        self.assertEqual(output['blocked_links'][0].get('review', 'pending'), 'pending')
        self.assertEqual(mine.preapprove(output, []), [])

    def test_drafts_cover_approved_pages_not_yet_sources(self):
        output = self.output()
        for item in mine.reviewed_items(output):
            item['review'] = 'approved'
        output['candidates'][1]['review'] = 'pre-approved'
        output['candidates'].append({**output['candidates'][0], 'url': 'https://www.sjsu.edu/rejected/',
                                     'final_url': 'https://www.sjsu.edu/rejected/', 'review': 'rejected'})
        sources = [{'slug': 'graduation', 'url': 'https://www.sjsu.edu/other/', 'raw_path': 'raw/graduation.html'},
                   {'slug': 'req', 'url': 'https://www.sjsu.edu/cmpe/graduate_programs/ms-ai/req.php',
                    'raw_path': 'raw/req.html'}]
        drafts = {d['url']: d for d in mine.draft_sources(output, sources)}
        self.assertEqual(len(drafts), 3)  # the ms-ai page is already a source
        graduation = drafts['https://www.sjsu.edu/gape/graduation/index.php']
        self.assertEqual((graduation['slug'], graduation['raw_path'], graduation['title']),
                         ('gape-graduation', 'raw/gape_graduation.html', 'Graduation'))
        self.assertEqual((graduation['scope'], graduation['role']), ('university_wide', 'policy_guidance'))
        self.assertEqual(graduation['discovery_review'], 'approved')
        policy = drafts['https://www.sjsu.edu/senate/docs/S15%203.pdf']
        self.assertEqual((policy['slug'], policy['format'], policy['title']), ('s15-3', 'pdf', 'Policy S15-3'))
        self.assertEqual(policy['discovery_review'], 'pre-approved')
        catalog = drafts['https://catalog.sjsu.edu/content.php?catoid=23&navoid=9']
        self.assertEqual(catalog['slug'], 'catalog-catoid-23-navoid-9')
        self.assertEqual((catalog['role'], catalog['catalog_year']), ('catalog', mine.CURRENT_CATALOG_YEAR))
        self.assertEqual(mine.suggest_metadata('https://www.sjsu.edu/ees/public-programs/ms-artificial-intelligence/'
                                               'faq.php'), {'scope': 'special_session', 'role': 'program'})
        self.assertNotIn('catalog_year', mine.suggest_metadata('https://catalog.sjsu.edu/content.php?catoid=17'))


if __name__ == '__main__':
    unittest.main()
