import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from cnn_mamba.common import splice_candidate_masks, start_stop_candidate_masks
from cnn_mamba.evaluate_gated_phase import BinnedBinaryMetrics
from cnn_mamba.prepare_human import parse_cds_phase_records as parse_human_phase
from cnn_mamba.human_annotations import parse_reference as parse_human_reference
from cnn_mamba.human_orf_qc import (
    EviAnnTranscript, evaluate_transcript_orf, expected_gff_phases,
)
from cnn_mamba.human_site_quality import (
    CodingSpanIndex, average_precision, cross_fitted_threshold_metrics,
    threshold_for_precision,
)
from cnn_mamba.average_checkpoints import main as average_checkpoints_main
from cnn_mamba.model import SpliceMamba
from cnn_mamba.mlm_pretrain import CNNMambaMLM, corrupt_for_mlm
from cnn_mamba.prepare_droso import (
    build_cds_boundary_mask, build_cds_track, build_phase_track,
)
from cnn_mamba.score_chromosome import SiteScoreWriter, encode, keep_bounds, masks
from cnn_mamba.train import (
    ap_or_loss_stop_decision, restore_lr_scheduler, PUDataset, training_batches,
    accumulation_groups, boundary_weighted_cds_loss, CountedWindows, loss_counts,
    candidate_count, candidate_loss, training_sampler_and_generator,
    restore_rng_state,
    cosine_learning_rate, masked_phase_loss, group_balanced_joint_frame_loss,
    shared_backbone_gradient_norm,
)
from cnn_mamba.temperature_scaling import (
    calibration_metrics, fit_temperature, joint_frame_targets,
)
from cnn_mamba.uniann_evaluate import parse_stats


class CoreTests(unittest.TestCase):
    def test_coding_span_index_requires_same_strand_and_substantial_overlap(self):
        index = CodingSpanIndex(
            {"a": ("chr1", "+"), "b": ("chr1", "-")},
            {"a": [(100, 200)], "b": [(300, 400)]},
            bin_size=50,
        )
        self.assertTrue(index.comparable("chr1", "+", 120, 220))
        self.assertFalse(index.comparable("chr1", "-", 120, 220))
        self.assertFalse(index.comparable("chr1", "+", 190, 290))

    def test_site_quality_metrics(self):
        labels = np.asarray([1, 0, 1, 0])
        scores = np.asarray([0.9, 0.8, 0.7, 0.1])
        self.assertAlmostEqual(average_precision(labels, scores), (1 + 2 / 3) / 2)
        point = threshold_for_precision(labels, scores, 2 / 3)
        self.assertAlmostEqual(point["threshold"], 0.7)
        self.assertAlmostEqual(point["precision"], 2 / 3)

    def test_site_quality_metrics_do_not_split_tied_scores(self):
        labels = np.asarray([1, 0, 1, 0])
        scores = np.asarray([0.8, 0.8, 0.8, 0.1])
        self.assertAlmostEqual(average_precision(labels, scores), 2 / 3)
        point = threshold_for_precision(labels, scores, 0.7)
        self.assertIsNone(point)

    def test_cross_fitted_threshold_never_uses_held_fold_labels(self):
        labels = np.asarray([1, 0, 1, 0, 1, 0])
        scores = np.asarray([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        folds = np.asarray([0, 0, 1, 1, 2, 2])
        result = cross_fitted_threshold_metrics(labels, scores, folds, 0.5)
        self.assertEqual(len(result["folds"]), 3)
        self.assertEqual(
            result["folds"][0]["threshold_fitted_without_held_fold"], 0.4
        )

    def test_expected_gff_phases_follow_spliced_cds_frame(self):
        self.assertEqual(expected_gff_phases([4, 5, 6]), [0, 2, 0])

    def test_human_orf_qc_is_transcript_oriented_on_both_strands(self):
        import pysam

        sequences = {
            "plus": "ATGAGTCCAGAATAA",
            "minus": "TTATTCTCCACTCAT",
        }
        with tempfile.TemporaryDirectory() as directory:
            fasta_path = Path(directory) / "synthetic.fa"
            fasta_path.write_text(
                "".join(f">{name}\n{sequence}\n" for name, sequence in sequences.items())
            )
            pysam.faidx(str(fasta_path))
            fasta = pysam.FastaFile(str(fasta_path))
            plus = EviAnnTranscript(
                "plus_tx", "chr1", "+", "complete", False, "g1",
                "ATG", "TAA", [(0, 4), (10, 15)],
                [(0, 4, 0), (10, 15, 2)],
            )
            minus = EviAnnTranscript(
                "minus_tx", "chr1", "-", "complete", False, "g2",
                "ATG", "TAA", [(0, 5), (11, 15)],
                [(0, 5, 2), (11, 15, 0)],
            )
            # The evaluator normally maps chr1 to NC_000001.11. Substitute
            # equivalent indexed accessions for this compact synthetic test.
            from cnn_mamba import human_orf_qc
            original = human_orf_qc.CHR_TO_NC["chr1"]
            try:
                human_orf_qc.CHR_TO_NC["chr1"] = "plus"
                plus_result = evaluate_transcript_orf(plus, fasta)
                human_orf_qc.CHR_TO_NC["chr1"] = "minus"
                minus_result = evaluate_transcript_orf(minus, fasta)
            finally:
                human_orf_qc.CHR_TO_NC["chr1"] = original
                fasta.close()
        for result in (plus_result, minus_result):
            self.assertTrue(result.orf_valid)
            self.assertEqual(result.start_codon, "ATG")
            self.assertEqual(result.stop_codon, "TAA")
            self.assertEqual(result.gt_ag_count, 1)
            self.assertTrue(result.phase_consistent)

    def test_cosine_learning_rate_stays_at_floor_after_horizon(self):
        base = 3e-4
        self.assertAlmostEqual(cosine_learning_rate(0, base, 1000, 100), 3e-6)
        self.assertAlmostEqual(cosine_learning_rate(1000, base, 1000, 100), 3e-5)
        self.assertAlmostEqual(cosine_learning_rate(2000, base, 1000, 100), 3e-5)

    def test_plateau_scheduler_resume(self):
        def make_scheduler():
            parameter = torch.nn.Parameter(torch.tensor(1.0))
            optimizer = torch.optim.SGD([parameter], lr=0.1)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", patience=1, factor=0.5)
            return optimizer, scheduler

        optimizer, scheduler = make_scheduler()
        for metric in (0.8, 0.7):
            scheduler.step(metric)
        saved = {"config": {"lr_scheduler": "plateau"},
                 "plateau_scheduler_state_dict": scheduler.state_dict(),
                 "plateau_base_lr": 0.1,
                 "optimizer_state_dict": optimizer.state_dict()}
        resumed_optimizer, resumed = make_scheduler()
        resumed_optimizer.load_state_dict(saved["optimizer_state_dict"])
        self.assertEqual(restore_lr_scheduler(saved, "plateau", resumed), 0.1)
        scheduler.step(0.7)
        resumed.step(0.7)
        self.assertEqual(resumed_optimizer.param_groups[0]["lr"], 0.05)
        self.assertEqual(resumed.state_dict(), scheduler.state_dict())
        with self.assertRaisesRegex(ValueError, "different LR scheduler"):
            restore_lr_scheduler(saved, "cosine", None)
        self.assertIsNone(restore_lr_scheduler({"config": {}}, "cosine", None))

    def test_ap_or_loss_stop_waits_for_both_and_ignores_lr_cuts(self):
        # A. thaliana EviAnn-label run (plateau LR cuts after epochs 7, 12, 17).
        # The last AP gain > 0.001 is at 13 and the last loss gain at 9, so
        # patience 4 stops at 17 although the LR was cut after epoch 12.
        ap = [.8005, .8256, .8374, .8677, .8582, .8558, .8545, .8894, .8921,
              .8861, .8890, .8915, .8973, .8982, .8982, .8958, .8928, .8930]
        loss = [.0332, .0279, .0277, .0223, .0233, .0241, .0240, .0198, .0190,
                .0207, .0210, .0200, .0197, .0202, .0205, .0219, .0216, .0235]
        history = [
            {"epoch": e, "mean_AP": a, "validation_loss": l}
            for e, (a, l) in enumerate(zip(ap, loss), 1)
        ]
        stops = [
            e for e in range(1, len(history) + 1)
            if ap_or_loss_stop_decision(history[:e], patience=4)["stop"]
        ]
        self.assertEqual(stops[0], 17)
        decision = ap_or_loss_stop_decision(history[:17], patience=4)
        self.assertEqual(decision["last_ap_improvement"], 13)
        self.assertEqual(decision["last_loss_improvement"], 9)
        # Patience 3 stops before the first LR cut can help (epoch 7).
        self.assertEqual(next(
            e for e in range(1, 19)
            if ap_or_loss_stop_decision(history[:e], patience=3)["stop"]
        ), 7)
        self.assertEqual(max(history[:17], key=lambda row: row["mean_AP"])["epoch"], 14)
        # A minimum epoch count only delays the stop.
        self.assertFalse(ap_or_loss_stop_decision(
            history[:7], patience=3, min_epochs=10)["stop"])
        # Either metric improving keeps training going.
        flat_ap = [{"epoch": e, "mean_AP": 0.5, "validation_loss": 1.0 - 0.01 * e}
                   for e in range(1, 11)]
        self.assertFalse(ap_or_loss_stop_decision(flat_ap, patience=2)["stop"])

    def test_human_phase_parser_normalizes_accession_and_chr_names(self):
        eviann = (
            "NC_000001.11\tEviAnn\tCDS\t2\t5\t.\t+\t1\tParent=x\n"
        )
        chess = (
            'chr1\tCHESS\tCDS\t8\t10\t.\t-\t2\ttranscript_id "y";\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            e_path = Path(directory) / "e.gff"
            c_path = Path(directory) / "c.gtf"
            e_path.write_text(eviann)
            c_path.write_text(chess)
            e_records = parse_human_phase(e_path, "eviann")
            c_records = parse_human_phase(c_path, "chess")
        self.assertEqual(e_records["chr1"]["+"], [(1, 5, 1)])
        self.assertEqual(c_records["chr1"]["-"], [(7, 10, 2)])

    def test_human_phase_parser_filters_eviann_transcripts(self):
        eviann = (
            "NC_000001.11\tEviAnn\tCDS\t2\t5\t.\t+\t1\tParent=keep\n"
            "NC_000001.11\tEviAnn\tCDS\t8\t10\t.\t+\t2\tParent=drop\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "e.gff"
            path.write_text(eviann)
            records = parse_human_phase(
                path, "eviann", allowed_transcripts={"keep"}
            )
        self.assertEqual(records["chr1"]["+"], [(1, 5, 1)])

    def test_human_reference_parser_supports_refseq_gff3(self):
        refseq = (
            "NC_000001.11\tBestRefSeq\tmRNA\t2\t20\t.\t+\t.\tID=rna-NM_1\n"
            "NC_000001.11\tBestRefSeq\texon\t2\t10\t.\t+\t.\tParent=rna-NM_1\n"
            "NC_000001.11\tBestRefSeq\tCDS\t4\t10\t.\t+\t0\tParent=rna-NM_1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "refseq.gff"
            path.write_text(refseq)
            meta, exons, cds = parse_human_reference(path)
        self.assertEqual(meta["rna-NM_1"], ("chr1", "+"))
        self.assertEqual(exons["rna-NM_1"], [(1, 10)])
        self.assertEqual(cds["rna-NM_1"], [(3, 10)])

    def test_candidate_masks(self):
        # A C G T G T A G A T G T A A
        sequence = torch.tensor([[0, 1, 2, 3, 2, 3, 0, 2, 0, 3, 2, 3, 0, 0]])
        donor, acceptor = splice_candidate_masks(sequence)
        start, stop = start_stop_candidate_masks(sequence)
        self.assertEqual(torch.where(donor[0])[0].tolist(), [2, 4, 10])
        self.assertEqual(torch.where(acceptor[0])[0].tolist(), [6])
        self.assertEqual(torch.where(start[0])[0].tolist(), [8])
        self.assertEqual(torch.where(stop[0])[0].tolist(), [5, 11])

    def test_candidate_negative_weight_preserves_legacy_at_one(self):
        sequence = torch.tensor([[2, 3, 2, 3, 0, 2]])  # GT, GT, AG
        labels = torch.tensor([[1, 0, 0, 0, 2, 0]])
        logits = torch.tensor(
            [[[0.1, 1.2, -0.2], [0.0, 0.0, 0.0],
              [1.0, -0.1, -0.2], [0.0, 0.0, 0.0],
              [-0.3, 0.2, 1.1], [0.0, 0.0, 0.0]]]
        )
        legacy = candidate_loss(logits, labels, sequence, "splice")
        explicit = candidate_loss(
            logits, labels, sequence, "splice", negative_weight=1.0
        )
        self.assertTrue(torch.equal(legacy, explicit))

    def test_candidate_negative_weight_uses_weighted_mean(self):
        sequence = torch.tensor([[2, 3, 2, 3, 0, 2]])  # GT, GT, AG
        labels = torch.tensor([[1, 0, 0, 0, 2, 0]])
        logits = torch.tensor(
            [[[0.1, 1.2, -0.2], [0.0, 0.0, 0.0],
              [1.0, -0.1, -0.2], [0.0, 0.0, 0.0],
              [-0.3, 0.2, 1.1], [0.0, 0.0, 0.0]]],
            requires_grad=True,
        )
        loss = candidate_loss(
            logits, labels, sequence, "splice", negative_weight=0.25
        )
        selected_logits = logits[0, [0, 2, 4]]
        selected_labels = labels[0, [0, 2, 4]]
        per_candidate = torch.nn.functional.cross_entropy(
            selected_logits, selected_labels, reduction="none"
        )
        weights = torch.tensor([1.0, 0.25, 1.0])
        expected = (per_candidate * weights).sum() / weights.sum()
        self.assertAlmostEqual(loss.item(), expected.item(), places=7)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_candidate_positive_weights_use_weighted_mean(self):
        sequence = torch.tensor([[0, 3, 2, 1, 1, 1, 3, 0, 0]])  # ATG, TAA
        labels = torch.tensor([[1, 0, 0, 0, 0, 0, 2, 0, 0]])
        logits = torch.tensor(
            [[[0.1, 1.2, -0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
              [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
              [-0.3, 0.2, 1.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            requires_grad=True,
        )
        position_weights = torch.ones_like(labels, dtype=torch.float32)
        position_weights[0, 6] = 0.3
        loss = candidate_loss(
            logits, labels, sequence, "start_stop",
            candidate_weights=position_weights,
        )
        selected_logits = logits[0, [0, 6]]
        selected_labels = labels[0, [0, 6]]
        per_candidate = torch.nn.functional.cross_entropy(
            selected_logits, selected_labels, reduction="none"
        )
        expected = (per_candidate * torch.tensor([1.0, 0.3])).sum() / 1.3
        self.assertAlmostEqual(loss.item(), expected.item(), places=7)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_accumulated_candidate_loss_matches_one_large_batch(self):
        rng = torch.Generator().manual_seed(0)

        def sample(high, shape=(2, 400)):
            return torch.randint(0, high, shape, generator=rng)

        # Unequal candidate counts; the last group is incomplete.
        batches = []
        for base_count in (4, 2, 4, 1, 4):
            sequence = sample(base_count)
            labels = torch.where(sample(50) == 0, sample(3), 0)
            batches.append((
                sequence, labels, sample(2), sample(2),
                torch.rand(2, 400, generator=rng),
            ))
        for task in ("splice", "start_stop"):
            for options in (
                {}, {"negative_weight": 0.25},
                {"negative_weight": 0.5, "ignore": 2, "propensity": 3,
                 "propensity_negative_weight": 0.1, "candidate_weights": 4},
            ):
                def arguments(batch):
                    return {
                        name: batch[value] if name in (
                            "ignore", "propensity", "candidate_weights"
                        ) else value
                        for name, value in options.items()
                    }

                def counts(batch):
                    return {"x": candidate_count(
                        batch[1], batch[0], task, **arguments(batch)
                    )}

                groups = list(accumulation_groups(batches, 2, counts))
                self.assertEqual(len(groups), len(batches))
                for start in (0, 2, 4):
                    group = groups[start:start + 2]
                    merged = tuple(
                        torch.cat(parts) for parts in zip(*(b for b, _ in group))
                    )
                    logits = torch.randn(
                        2 * len(group), 400, 3, generator=rng,
                        requires_grad=True,
                    )
                    large = candidate_loss(
                        logits, merged[1], merged[0], task, **arguments(merged)
                    )
                    accumulated = sum(
                        scales["x"] * candidate_loss(
                            part, batch[1], batch[0], task, **arguments(batch)
                        )
                        for part, (batch, scales) in zip(logits.split(2), group)
                    ) / len(group)
                    torch.testing.assert_close(accumulated, large)
                    torch.testing.assert_close(
                        torch.autograd.grad(accumulated, logits),
                        torch.autograd.grad(large, logits),
                    )
                for _, scales in accumulation_groups(batches, 1, counts):
                    self.assertEqual(scales["x"], 1.0)

    def test_training_batches_skip_counts_without_accumulation(self):
        unit = {"splice": 1.0, "start_stop": 1.0, "coding": 1.0, "noncoding": 1.0}
        with patch("cnn_mamba.train.loss_counts", side_effect=AssertionError):
            self.assertEqual(list(training_batches([1, 3], 1)), [(1, unit), (3, unit)])

    def test_window_counts_follow_shuffled_indices_across_workers(self):
        rng = torch.Generator().manual_seed(42)
        def sample(n):
            return torch.randint(n, (7, 101), generator=rng)

        data = torch.utils.data.TensorDataset(
            sample(4), sample(3), sample(3), *[sample(2) for _ in range(11)],
            torch.rand(7, 101, generator=rng), sample(2), sample(2),
        )
        for joint, workers in [(0.0, 0), (0.1, 2)]:
            args = SimpleNamespace(
                mode="ignore", splice_unsupervised_prefixes=[], workers=workers,
                candidate_propensity_root="weights", candidate_negative_weight=0.3,
                candidate_propensity_negative_weight=0.15, use_start_stop_weights=True,
                joint_frame_aux_weight=joint,
            )
            cached = CountedWindows(data, args)
            self.assertEqual(cached.counts.dtype, torch.float32)
            self.assertEqual(cached.counts.shape, (7, 4 if joint else 2))
            loader = torch.utils.data.DataLoader(
                cached, batch_size=3, num_workers=workers, timeout=30 if workers else 0,
            )
            list(loader)
            self.assertTrue(torch.isfinite(cached.counts).all())
            # A resumed run creates a fresh dataset, independent of the old cache.
            restarted = CountedWindows(data, args)
            self.assertTrue(torch.isnan(restarted.counts).all())
            torch.testing.assert_close(restarted[3][1], cached.counts[3])
            order = [5, 1, 0, 3, 6, 2, 4]
            batches = torch.utils.data.DataLoader(data, batch_size=3, sampler=order)
            expected = list(accumulation_groups(batches, 2, lambda b: loss_counts(b, args)))
            shuffled = torch.utils.data.DataLoader(cached, batch_size=3, sampler=order)
            with patch("cnn_mamba.train.loss_counts", side_effect=AssertionError):
                actual = list(training_batches(shuffled, 2))
            self.assertEqual(len(actual), 3)
            for (batch, scales), (reference, target) in zip(actual, expected):
                torch.testing.assert_close(batch, reference)
                self.assertEqual(scales.keys(), target.keys())
                for key in target:
                    self.assertAlmostEqual(scales[key], target[key], places=6)

    def test_fresh_shuffle_order_matches_the_shared_generator(self):
        """A fresh run keeps the batch order the shared-generator code produced."""
        data = torch.utils.data.TensorDataset(torch.arange(16))
        for workers in (0, 2):
            legacy_generator = torch.Generator().manual_seed(42)
            legacy = torch.utils.data.DataLoader(
                data, batch_size=4, shuffle=True, generator=legacy_generator,
                num_workers=workers, persistent_workers=workers > 0,
                timeout=30 if workers else 0, drop_last=True,
            )
            generator = torch.Generator().manual_seed(42)
            sampler, worker_generator = training_sampler_and_generator(
                data, None, generator, 42, workers
            )
            current = torch.utils.data.DataLoader(
                data, batch_size=4, sampler=sampler, shuffle=False,
                generator=worker_generator, num_workers=workers,
                persistent_workers=workers > 0, timeout=30 if workers else 0,
                drop_last=True,
            )
            for _ in range(3):
                self.assertEqual(
                    [batch[0].tolist() for batch in current],
                    [batch[0].tolist() for batch in legacy],
                )

    def test_resumed_shuffle_order_matches_uninterrupted(self):
        """Restoring both generator states puts a resumed run on the same batch order."""
        data = torch.utils.data.TensorDataset(torch.arange(16))

        def loader(sampler, worker_generator, workers):
            return torch.utils.data.DataLoader(
                data, batch_size=4, sampler=sampler, shuffle=False,
                generator=worker_generator, num_workers=workers,
                persistent_workers=workers > 0, timeout=30 if workers else 0,
                drop_last=True,
            )

        for workers in (0, 2):
            generator = torch.Generator().manual_seed(42)
            sampler, worker_generator = training_sampler_and_generator(
                data, None, generator, 42, workers
            )
            uninterrupted = loader(sampler, worker_generator, workers)
            orders, checkpoint = [], None
            for epoch in range(6):
                orders.append([batch[0].tolist() for batch in uninterrupted])
                if epoch == 2:  # what the trainer writes at the end of the epoch
                    checkpoint = {
                        "data_generator_state": generator.get_state(),
                        "worker_generator_state": worker_generator.get_state(),
                    }

            # A resumed process: fresh objects, states restored, no fresh draw.
            generator = torch.Generator().manual_seed(42)
            sampler, worker_generator = training_sampler_and_generator(
                data, None, generator, 42, workers
            )
            generator.set_state(checkpoint["data_generator_state"])
            worker_generator.set_state(checkpoint["worker_generator_state"])
            resumed = loader(sampler, worker_generator, workers)
            self.assertEqual(
                [[batch[0].tolist() for batch in resumed] for _ in range(3)],
                orders[3:],
            )

    def test_single_process_loader_keeps_the_shared_generator(self):
        """With --workers 0 nothing is split: the loader keeps the shuffling generator."""
        data = torch.utils.data.TensorDataset(torch.arange(16))
        generator = torch.Generator().manual_seed(42)
        _, worker_generator = training_sampler_and_generator(data, None, generator, 42, 0)
        self.assertIs(worker_generator, generator)

    def test_custom_sampler_keeps_its_own_draws(self):
        """With a custom sampler the shuffling stream is untouched, as before."""
        data = torch.utils.data.TensorDataset(torch.arange(16))
        generator = torch.Generator().manual_seed(42)
        reference = torch.Generator().manual_seed(42)
        sampler = torch.utils.data.SequentialSampler(data)
        returned, worker_generator = training_sampler_and_generator(
            data, sampler, generator, 42, 2
        )
        self.assertIs(returned, sampler)
        self.assertTrue(torch.equal(generator.get_state(), reference.get_state()))
        self.assertTrue(torch.equal(
            worker_generator.get_state(), torch.Generator().manual_seed(42).get_state()
        ))

    def test_restore_keeps_the_shuffle_stream_when_nothing_was_split(self):
        """--workers 0 shares the shuffling generator: restoring must not reseed it."""
        data = torch.utils.data.TensorDataset(torch.arange(16))
        for saved in (
            {},  # checkpoint written before the generators were split
            {"worker_generator_state": torch.Generator().manual_seed(7).get_state()},
        ):
            generator = torch.Generator().manual_seed(42)
            sampler, worker_generator = training_sampler_and_generator(
                data, None, generator, 42, 0
            )
            self.assertIs(worker_generator, generator)
            expected = torch.Generator().manual_seed(42)
            torch.randperm(16, generator=expected)  # one epoch consumed before the checkpoint
            state = expected.get_state()
            restore_rng_state(
                {"data_generator_state": state, **saved}, generator, worker_generator, 42
            )
            self.assertTrue(torch.equal(generator.get_state(), state))
            self.assertEqual(
                torch.randperm(16, generator=generator).tolist(),
                torch.randperm(16, generator=expected).tolist(),
            )

    def test_restore_reseeds_a_separate_worker_generator(self):
        """With workers the loader has its own generator, restored or seeded from --seed."""
        data = torch.utils.data.TensorDataset(torch.arange(16))
        shuffle_state = torch.Generator().manual_seed(42).get_state()
        saved_worker = torch.Generator().manual_seed(7).get_state()
        for saved, expected_worker in (
            ({}, torch.Generator().manual_seed(42).get_state()),
            ({"worker_generator_state": saved_worker}, saved_worker),
        ):
            generator = torch.Generator().manual_seed(1)
            _, worker_generator = training_sampler_and_generator(data, None, generator, 42, 2)
            self.assertIsNot(worker_generator, generator)
            restore_rng_state(
                {"data_generator_state": shuffle_state, **saved},
                generator, worker_generator, 42,
            )
            self.assertTrue(torch.equal(generator.get_state(), shuffle_state))
            self.assertTrue(torch.equal(worker_generator.get_state(), expected_worker))

    def test_restore_puts_back_the_cpu_rng_stream(self):
        """The CPU RNG state is restored, so dropout and init draws continue."""
        generator = torch.Generator().manual_seed(1)
        torch.manual_seed(99)
        saved_cpu = torch.get_rng_state()
        expected = torch.rand(4)
        torch.manual_seed(1234)  # a resumed process starts somewhere else entirely
        restore_rng_state({"cpu_rng_state": saved_cpu}, generator, generator, 42)
        torch.testing.assert_close(torch.rand(4), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_restore_puts_back_the_cuda_rng_stream(self):
        """The CUDA RNG state is restored, which is what repeats dropout masks on resume."""
        generator = torch.Generator().manual_seed(1)
        torch.cuda.manual_seed_all(99)
        saved = torch.cuda.get_rng_state_all()
        dropout = torch.nn.Dropout(0.5)
        reference = dropout(torch.ones(256, device="cuda"))
        torch.cuda.manual_seed_all(1234)
        restore_rng_state({"cuda_rng_state": saved}, generator, generator, 42)
        torch.testing.assert_close(dropout(torch.ones(256, device="cuda")), reference)

    def test_restore_takes_the_training_device_from_another_host(self):
        """A state list from a host with another GPU count still restores the training device."""
        generator = torch.Generator().manual_seed(1)
        logger = SimpleNamespace(messages=[])
        logger.info = logger.messages.append
        states = [torch.full((16,), index, dtype=torch.uint8) for index in range(4)]
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1), \
                patch("torch.cuda.set_rng_state_all", side_effect=AssertionError) as restore_all, \
                patch("torch.cuda.set_rng_state") as restore_one:
            restore_rng_state({"cuda_rng_state": states}, generator, generator, 42, logger)
        restore_all.assert_not_called()
        restore_one.assert_called_once()
        self.assertTrue(torch.equal(restore_one.call_args.args[0], states[0]))
        self.assertEqual(len(logger.messages), 1)
        self.assertIn("4 CUDA RNG states", logger.messages[0])

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_restore_from_another_host_repeats_the_dropout_mask(self):
        """The salvaged state is the one the training device needs."""
        generator = torch.Generator().manual_seed(1)
        torch.cuda.manual_seed_all(99)
        saved = torch.cuda.get_rng_state_all()
        dropout = torch.nn.Dropout(0.5)
        reference = dropout(torch.ones(256, device="cuda"))
        torch.cuda.manual_seed_all(1234)
        # A checkpoint written where more devices were visible than there are here.
        padded = saved + [torch.zeros_like(saved[0]) for _ in range(torch.cuda.device_count() + 1)]
        restore_rng_state({"cuda_rng_state": padded}, generator, generator, 42)
        torch.testing.assert_close(dropout(torch.ones(256, device="cuda")), reference)

    def test_averaging_drops_every_resumable_state(self):
        """An averaged checkpoint stays an inference artifact: no optimizer or RNG state."""
        resumable = {
            "optimizer_state_dict": {"state": {}},
            "scaler_state_dict": {"scale": torch.tensor(1.0)},
            "data_generator_state": torch.Generator().get_state(),
            "worker_generator_state": torch.Generator().get_state(),
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": [torch.zeros(16, dtype=torch.uint8)],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for index, value in enumerate((1.0, 3.0)):
                path = root / f"epoch_{index}.pt"
                torch.save(
                    {"epoch": index, "model_state_dict": {"w": torch.full((2,), value)},
                     "config": {"architecture": "cnn_mamba"}, **resumable},
                    path,
                )
                sources.append(str(path))
            output = root / "averaged.pt"
            with patch("sys.argv", ["average_checkpoints", "--checkpoints", *sources,
                                    "--output", str(output)]):
                average_checkpoints_main()
            averaged = torch.load(output, map_location="cpu", weights_only=False)
            torch.testing.assert_close(
                averaged["model_state_dict"]["w"], torch.full((2,), 2.0)
            )
            for key in resumable:
                self.assertNotIn(key, averaged)

    def test_model_shapes_without_mamba_layers(self):
        model = SpliceMamba(d_model=16, d_state=8, n_layers=0, dropout=0.0,
                            architecture="cnn_mamba", cnn_kernel_size=7)
        outputs = model(torch.randint(0, 5, (2, 101)))
        self.assertEqual(outputs[0].shape, (2, 101, 3))
        self.assertEqual(outputs[1].shape, (2, 101, 3))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_concurrent_directions_match_single_stream(self):
        for architecture, checkpointing in (("cnn_mamba", False), ("cnn_mamba", True), ("mamba", False)):
            with self.subTest(architecture=architecture, checkpointing=checkpointing):
                torch.manual_seed(0)
                model = SpliceMamba(d_model=64, d_state=16, n_layers=2, dropout=0.0,
                                    architecture=architecture).cuda()
                model.gradient_checkpointing = checkpointing
                sequence = torch.randint(0, 5, (2, 512), device="cuda")
                state_keys = set(model.state_dict())

                def run(enabled):
                    model.zero_grad(set_to_none=True)
                    model.set_concurrent_directions(enabled)
                    outputs = model(sequence)
                    sum(output.float().square().mean() for output in outputs).backward()
                    grads = {name: p.grad.clone() for name, p in model.named_parameters()
                             if p.grad is not None}
                    return [output.detach() for output in outputs], grads

                reference_outputs, reference_grads = run(False)
                outputs, grads = run(True)
                self.assertEqual(state_keys, set(model.state_dict()))
                self.assertEqual(reference_grads.keys(), grads.keys())
                for a, b in zip(reference_outputs, outputs):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for name in reference_grads:
                    torch.testing.assert_close(reference_grads[name], grads[name], rtol=0, atol=0)

    def test_mlm_corruption_masks_only_acgt_and_uses_mask_token(self):
        sequence = torch.tensor([[0, 1, 2, 3, 4] * 200])
        generator = torch.Generator().manual_seed(7)
        corrupted, targets = corrupt_for_mlm(
            sequence, mask_rate=0.15, span_length=3, generator=generator
        )
        chosen = targets != -100
        self.assertTrue(chosen.any())
        self.assertTrue((sequence[chosen] < 4).all())
        self.assertTrue((targets[sequence == 4] == -100).all())
        self.assertTrue((corrupted <= 5).all())
        self.assertTrue((corrupted == 5).any())

    def test_mlm_transfer_discards_mask_embedding_and_task_heads(self):
        model = CNNMambaMLM(
            d_model=16, d_state=8, n_layers=0, dropout=0.0,
            cnn_kernel_size=7,
        )
        transferred = model.transfer_state_dict()
        self.assertEqual(transferred["embedding.weight"].shape, (5, 16))
        self.assertFalse(any("head" in name for name in transferred))
        downstream = SpliceMamba(
            d_model=16, d_state=8, n_layers=0, dropout=0.0,
            architecture="cnn_mamba", cnn_kernel_size=7,
        )
        incompatible = downstream.load_state_dict(transferred, strict=False)
        self.assertFalse(incompatible.unexpected_keys)
        self.assertTrue(all("head" in name for name in incompatible.missing_keys))

    def test_frame_branch_and_phase_head_shapes(self):
        model = SpliceMamba(
            d_model=16, d_state=8, n_layers=0, dropout=0.0,
            architecture="cnn_mamba", cnn_kernel_size=7,
            frame_dilation=3, phase_auxiliary=True,
            cds_auxiliary=True,
        )
        outputs = model(
            torch.randint(0, 5, (2, 101)),
            return_phase=True, return_cds=True,
        )
        self.assertEqual(len(outputs), 4)
        for output in outputs[:3]:
            self.assertEqual(output.shape, (2, 101, 3))
        self.assertEqual(outputs[3].shape, (2, 101, 2))

    def test_four_state_joint_frame_head_shape(self):
        model = SpliceMamba(
            d_model=16, d_state=8, n_layers=0, dropout=0.0,
            architecture="cnn_mamba", cnn_kernel_size=7,
            frame_dilation=3, joint_frame_auxiliary=True,
        )
        outputs = model(
            torch.randint(0, 5, (2, 101)), return_joint_frame=True
        )
        self.assertEqual(len(outputs), 3)
        self.assertEqual(outputs[2].shape, (2, 101, 4))

    def test_group_balanced_joint_frame_loss(self):
        logits = torch.zeros(1, 6, 4, requires_grad=True)
        phase = torch.tensor([[0, 1, 2, 0, 0, 0]])
        phase_mask = torch.tensor([[True, True, True, False, False, False]])
        cds = torch.tensor([[True, True, True, False, False, True]])
        loss = group_balanced_joint_frame_loss(
            logits, phase, phase_mask, cds, noncoding_weight=0.1
        )
        self.assertAlmostEqual(loss.item(), 1.1 * np.log(4), places=6)
        loss.backward()
        # The final CDS base has conflicting/unknown phase and is excluded.
        self.assertTrue(torch.equal(logits.grad[0, 5], torch.zeros(4)))
        self.assertIsNotNone(logits.grad)

    def test_group_balanced_joint_frame_loss_respects_valid_mask(self):
        logits = torch.zeros(1, 5, 4, requires_grad=True)
        phase = torch.tensor([[0, 1, 2, 0, 0]])
        phase_mask = torch.tensor([[True, True, True, False, False]])
        cds = torch.tensor([[True, True, True, False, False]])
        valid = torch.tensor([[True, False, True, True, False]])
        loss = group_balanced_joint_frame_loss(
            logits, phase, phase_mask, cds,
            noncoding_weight=0.1, valid_mask=valid,
        )
        self.assertAlmostEqual(loss.item(), 1.1 * np.log(4), places=6)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[0, 1], torch.zeros(4)))
        self.assertTrue(torch.equal(logits.grad[0, 4], torch.zeros(4)))

    def test_accumulated_joint_frame_loss_matches_one_large_batch(self):
        # Coding bases: 5 in one micro-batch, 0 in the other.
        phase = torch.tensor([[0, 1, 2, 0, 1, 0], [0] * 6])
        cds = torch.tensor([[1, 1, 1, 1, 1, 0], [0] * 6])
        valid = torch.tensor([[1] * 6, [1, 1, 1, 0, 0, 0]])
        batches = list(zip(phase.split(1), cds.split(1), valid.split(1)))
        logits = torch.randn(
            2, 6, 4, generator=torch.Generator().manual_seed(0),
            requires_grad=True,
        )
        large = group_balanced_joint_frame_loss(
            logits, phase, cds, cds, 0.1, valid
        )

        def counts(batch):
            return {
                "coding": (batch[1] & batch[2]).sum().item(),
                "noncoding": ((1 - batch[1]) & batch[2]).sum().item(),
            }

        accumulated = sum(
            group_balanced_joint_frame_loss(
                part, p, c, c, 0.1 * scales["noncoding"], v, scales["coding"]
            )
            for part, ((p, c, v), scales) in zip(
                logits.split(1), accumulation_groups(batches, 2, counts)
            )
        ) / 2
        torch.testing.assert_close(accumulated, large)
        torch.testing.assert_close(
            torch.autograd.grad(accumulated, logits),
            torch.autograd.grad(large, logits),
        )

    def test_joint_frame_targets_exclude_ambiguous_cds(self):
        phase = torch.tensor([[0, 1, 2, 0, 0]])
        phase_mask = torch.tensor([[True, True, True, False, False]])
        cds = torch.tensor([[True, True, True, False, True]])
        targets, valid = joint_frame_targets(phase, phase_mask, cds)
        self.assertEqual(targets.tolist(), [[1, 2, 3, 0, 0]])
        self.assertEqual(valid.tolist(), [[True, True, True, True, False]])

    def test_temperature_scaling_softens_without_changing_argmax(self):
        torch.manual_seed(7)
        base = torch.randn(4000, 4)
        targets = torch.distributions.Categorical(logits=base).sample()
        overconfident = base * 3.0
        temperature = fit_temperature(overconfident, targets)
        before = calibration_metrics(overconfident, targets)
        after = calibration_metrics(overconfident, targets, temperature)
        self.assertGreater(temperature, 1.5)
        self.assertLess(after["nll"], before["nll"])
        self.assertLess(
            after["mean_max_probability"], before["mean_max_probability"]
        )
        self.assertTrue(torch.equal(
            overconfident.argmax(-1), (overconfident / temperature).argmax(-1)
        ))

    def test_phase_tracks_follow_transcript_direction(self):
        plus = build_phase_track([(2, 8, 0)], 10, "+")
        minus = build_phase_track([(2, 8, 0)], 10, "-")
        self.assertEqual(plus[2:8].tolist(), [0, 1, 2, 0, 1, 2])
        self.assertEqual(minus[2:8][::-1].tolist(), [0, 1, 2, 0, 1, 2])

    def test_conflicting_phase_tracks_are_masked(self):
        track = build_phase_track([(0, 6, 0), (0, 6, 1)], 6, "+")
        self.assertTrue((track == -2).all())

    def test_conflicting_phase_tracks_remain_cds(self):
        track = build_cds_track([(0, 6, 0), (0, 6, 1)], 8)
        self.assertEqual(track.tolist(), [True] * 6 + [False] * 2)

    def test_cds_boundary_mask_uses_only_real_chromosome_transitions(self):
        track = np.asarray([True, True, True, False, False, False], dtype=bool)
        mask = build_cds_boundary_mask(track, radius=1)
        self.assertEqual(mask.tolist(), [False, False, True, True, False, False])

    def test_boundary_weighted_cds_loss_separately_averages_regions(self):
        logits = torch.zeros(1, 4, 2, requires_grad=True)
        labels = torch.tensor([[0, 1, 1, 0]])
        boundary = torch.tensor([[False, True, True, False]])
        loss = boundary_weighted_cds_loss(
            logits, labels, boundary, far_weight=0.1
        )
        self.assertAlmostEqual(loss.item(), 1.1 * np.log(2), places=6)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_window_ownership(self):
        self.assertEqual(keep_bounds(0, 3, 10_000, 5_000), (0, 7_500))
        self.assertEqual(keep_bounds(1, 3, 10_000, 5_000), (2_500, 7_500))
        self.assertEqual(keep_bounds(2, 3, 10_000, 5_000), (2_500, 10_000))

    def test_binned_binary_metrics_separates_perfect_scores(self):
        metric = BinnedBinaryMetrics(bins=16)
        metric.add(
            np.asarray([0.01, 0.1, 0.9, 0.99], dtype=np.float32),
            np.asarray([False, False, True, True]),
        )
        result = metric.metrics()
        self.assertAlmostEqual(result["AP"], 1.0)
        self.assertAlmostEqual(result["best_F1"], 1.0)

    def test_joint_phase_cds_dataset_layout_and_backward(self):
        length = 12
        with tempfile.TemporaryDirectory() as directory:
            arrays = {
                "sequence": np.asarray([0, 3, 2, 3] * 3, dtype=np.uint8),
                "labels": np.zeros(length, dtype=np.int8),
                "start_stop_labels": np.zeros(length, dtype=np.int8),
                "chess_labels": np.zeros(length, dtype=np.int8),
                "chess_start_stop_labels": np.zeros(length, dtype=np.int8),
                "phase_labels": np.arange(length, dtype=np.int8) % 3,
                "phase_mask": np.ones(length, dtype=bool),
                "reference_phase_labels": np.arange(length, dtype=np.int8) % 3,
                "reference_phase_mask": np.ones(length, dtype=bool),
                "cds_labels": np.asarray([0, 1] * 6, dtype=bool),
                "reference_cds_labels": np.asarray([1, 0] * 6, dtype=bool),
                "cds_boundary_mask": np.asarray(
                    [False, True, True, False] * 3, dtype=bool
                ),
                "reference_cds_boundary_mask": np.asarray(
                    [True, True, False, False] * 3, dtype=bool
                ),
            }
            np.savez_compressed(Path(directory) / "sample.npz", **arrays)
            batch = PUDataset(
                Path(directory), require_phase=True, require_cds=True,
                require_cds_boundary=True,
            )[0]
        self.assertEqual(len(batch), 17)
        self.assertTrue(torch.equal(batch[11], torch.from_numpy(arrays["cds_labels"])))
        self.assertTrue(torch.equal(
            batch[15], torch.from_numpy(arrays["cds_boundary_mask"])
        ))
        model = SpliceMamba(
            d_model=16, d_state=8, n_layers=0, dropout=0.0,
            architecture="cnn_mamba", cnn_kernel_size=7,
            frame_dilation=3, phase_auxiliary=True, cds_auxiliary=True,
        )
        sequence = batch[0].unsqueeze(0)
        splice, start_stop, phase, cds = model(
            sequence, return_phase=True, return_cds=True
        )
        loss = (
            0.25 * candidate_loss(splice, batch[1].unsqueeze(0), sequence, "splice")
            + candidate_loss(
                start_stop, batch[2].unsqueeze(0), sequence, "start_stop"
            )
            + 0.1 * masked_phase_loss(
                phase, batch[7].unsqueeze(0), batch[8].unsqueeze(0)
            )
            + 0.1 * torch.nn.functional.cross_entropy(
                cds.reshape(-1, 2), batch[11].reshape(-1)
            )
        )
        shared = tuple(
            parameter for name, parameter in model.named_parameters()
            if not name.startswith((
                "splice_head.", "start_stop_head.", "phase_head.",
                "cds_head.", "frame_branch.",
            ))
        )
        cds_norm = shared_backbone_gradient_norm(
            torch.nn.functional.cross_entropy(
                cds.reshape(-1, 2), batch[11].reshape(-1)
            ),
            shared,
        )
        self.assertGreater(cds_norm, 0.0)
        self.assertTrue(all(parameter.grad is None for parameter in shared))
        loss.backward()
        self.assertIsNotNone(model.cds_head.weight.grad)

    def test_reference_training_labels_swap_only_training_slots(self):
        length = 12
        rng = np.random.default_rng(0)
        arrays = {
            "sequence": np.asarray([0, 3, 2, 3] * 3, dtype=np.uint8),
            "labels": rng.integers(0, 3, length).astype(np.int8),
            "start_stop_labels": rng.integers(0, 3, length).astype(np.int8),
            "splice_ignore": np.ones(length, dtype=bool),
            "start_stop_ignore": np.ones(length, dtype=bool),
            "reference_labels": rng.integers(0, 3, length).astype(np.int8),
            "reference_start_stop_labels": rng.integers(0, 3, length).astype(np.int8),
            "phase_labels": rng.integers(0, 3, length).astype(np.int8),
            "phase_mask": rng.integers(0, 2, length).astype(bool),
            "reference_phase_labels": rng.integers(0, 3, length).astype(np.int8),
            "reference_phase_mask": rng.integers(0, 2, length).astype(bool),
            "cds_labels": rng.integers(0, 2, length).astype(bool),
            "reference_cds_labels": rng.integers(0, 2, length).astype(bool),
            "joint_frame_mask": rng.integers(0, 2, length).astype(bool),
            "reference_joint_frame_mask": rng.integers(0, 2, length).astype(bool),
        }
        with tempfile.TemporaryDirectory() as directory:
            np.savez_compressed(Path(directory) / "sample.npz", **arrays)
            kwargs = dict(require_phase=True, require_cds=True)
            eviann = PUDataset(Path(directory), **kwargs)[0]
            reference = PUDataset(
                Path(directory), training_labels="reference", **kwargs
            )[0]
            with self.assertRaises(ValueError):
                PUDataset(Path(directory), training_labels="reference",
                          require_start_stop_weights=True, **kwargs)
        self.assertEqual(len(reference), 15)
        # training slot -> stored reference slot
        for train_slot, reference_slot in ((1, 5), (2, 6), (7, 9), (8, 10), (11, 12), (13, 14)):
            self.assertTrue(torch.equal(reference[train_slot], eviann[reference_slot]))
            self.assertTrue(torch.equal(reference[reference_slot], eviann[reference_slot]))
        self.assertFalse(torch.equal(eviann[1], eviann[5]))
        self.assertEqual(int(reference[3].sum()), 0)
        self.assertEqual(int(reference[4].sum()), 0)
        self.assertEqual(int(eviann[3].sum()), length)

    def test_union_coding_regions_merges_per_strand(self):
        from cnn_mamba.prepare_human import union_coding_regions
        a = {"chr1": {"+": [(0, 10), (50, 60)], "-": [(5, 8)]}}
        b = {"chr1": {"+": [(8, 20)], "-": []}, "chr2": {"+": [], "-": [(1, 2)]}}
        union = union_coding_regions(a, b)
        self.assertEqual(union["chr1"]["+"], [(0, 20), (50, 60)])
        self.assertEqual(union["chr1"]["-"], [(5, 8)])
        self.assertEqual(union["chr2"]["-"], [(1, 2)])

    def test_stats_parser(self):
        text = (
            "Reference mRNAs : 120 in 100 loci (90 multi-exon)\n"
            "Query mRNAs : 100 in 90 loci (80 multi-exon)\n"
            "Locus level:    75.0     |    80.0\n"
            "Matching loci: 72\nMissed loci: 10/100\nNovel loci: 3/90\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.stats"
            path.write_text(text)
            row = parse_stats(path)
        self.assertEqual(row["f1"], 77.41935483870968)
        self.assertEqual(row["reference_loci"], 100)
        self.assertEqual(row["predicted_loci"], 90)


    def test_site_score_writer_takes_each_candidate_from_its_owning_window(self):
        import pysam

        rng = np.random.default_rng(0)
        length, window, stride = 1037, 200, 100
        text = "".join(rng.choice(list("ACGT"), size=length))
        with tempfile.TemporaryDirectory() as directory:
            fasta_path = Path(directory) / "toy.fa"
            fasta_path.write_text(f">toy\n{text}\n")
            pysam.faidx(str(fasta_path))
            fasta = pysam.FastaFile(str(fasta_path))
            output = Path(directory) / "sites"
            writer = SiteScoreWriter(output, fasta, "toy", length)
            starts = list(range(0, length, stride))
            expected = {}
            for index, start in enumerate(starts):
                piece = text[start:start + window]
                sequence = encode(piece + "N" * (window - len(piece)))
                # Encode the window and genomic position in the probability.
                splice = np.zeros((window, 3), dtype=np.float32)
                start_stop = np.zeros((window, 3), dtype=np.float32)
                splice[:, 1] = splice[:, 2] = start_stop[:, 1] = start_stop[:, 2] = (
                    index * 10_000 + start + np.arange(window)
                )
                left, right = keep_bounds(index, len(starts), window, stride)
                writer.add(start, sequence, splice, start_stop, left, right)
                for position in range(start + left, min(start + right, length)):
                    expected.setdefault(position, index * 10_000 + position)
            fasta.close()
            writer.finish({"schema": "test"})

            genome = masks(encode(text))
            for name, size in (("donor", 2), ("acceptor", 2), ("start", 3), ("stop", 3)):
                positions = np.load(output / f"{name}_positions0.npy")
                scores = np.load(output / f"{name}_scores.npy")
                truth = np.flatnonzero(genome[name][:length - size + 1])
                np.testing.assert_array_equal(positions, truth)
                np.testing.assert_array_equal(
                    scores, [expected[int(position)] for position in positions]
                )
            self.assertTrue((output / ".complete.json").is_file())

if __name__ == "__main__":
    unittest.main()
