"""CPU preparation tests only; not Engram GPU or prefix-cache qualification."""
import unittest

from prepare_prefix_candidate import render


class PrefixPreparationTests(unittest.TestCase):
    def test_single_flag_change_leaves_model_math_and_budget_settings_intact(self):
        source = "#!/bin/bash\nexport IQ_HOT=50\nexport EXTRA_ARGS='--speculative-config {}'\nexec bash launcher.sh\n"
        candidate = render(source)
        self.assertIn("export EXTRA_ARGS='--speculative-config {} --enable-prefix-caching'", candidate)
        self.assertIn('export IQ_HOT=50', candidate)
        self.assertIn('DSV41_CANDIDATE_WINDOW', candidate)
        self.assertEqual(candidate.count('--enable-prefix-caching'), 1)
        self.assertEqual(candidate.count('exec bash launcher.sh'), 1)

    def test_unknown_shell_layout_fails_closed(self):
        with self.assertRaises(ValueError):
            render('#!/bin/bash\nexec bash production.sh\n')
        with self.assertRaises(ValueError):
            render("#!/bin/bash\nexport EXTRA_ARGS='--enable-prefix-caching'\n")


if __name__ == '__main__':
    unittest.main()
