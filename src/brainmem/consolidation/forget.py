"""Oubli adaptatif (doc 01 §8, doc 02 §8.3).

L'oubli est un processus ACTIF et RÉVERSIBLE, modulé par la valeur. On ne supprime
jamais dur : on archive (cold tier, ``unarchive`` possible).

Garde-fou central (CLAUDE.md / réversibilité / deux niveaux) : on n'archive un
épisode QUE si son information SURVIT dans un quasi-doublon ENCORE actif. Autrement
dit, l'oubli ne compresse que de la REDONDANCE avérée (doc 02 §8.3 : « remplacer N
épisodes redondants ») — jamais un souvenir unique. C'est ce qui protège l'evidence
sur une tâche de récupération : un tour de dialogue unique n'est jamais jeté juste
parce que le temps a fait décroître sa force.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..plasticity import decay


@dataclass
class ForgetResult:
    archived_ids: list = field(default_factory=list)
    protected: int = 0  # candidats faibles mais UNIQUES -> protégés (info préservée)


def forget(episodic_store, config, now: float) -> ForgetResult:
    result = ForgetResult()
    ids, mat = episodic_store.embedding_matrix()      # actifs uniquement (snapshot)
    pos = {ep_id: row for row, ep_id in enumerate(ids)}
    archived_now: set = set()                          # garde au moins 1 copie/grappe

    for ep in episodic_store.active():
        eff = decay.effective(ep, now, config.decay_lambda)
        age = now - ep.created_at
        weak = eff < config.forget_strength_threshold
        covered = bool(ep.consolidated and ep.gist_refs)
        old_enough = age >= config.forget_min_age
        if not (weak and covered and old_enough):
            continue

        # Redondance : existe-t-il un quasi-doublon ENCORE actif (non archivé à
        # cette passe) ? Si oui, l'info survit -> on peut archiver ; sinon PROTÈGE.
        redundant = False
        row = pos.get(ep.id)
        if row is not None and mat.shape[0] > 1:
            sims = mat @ mat[row]
            for j, other_id in enumerate(ids):
                if (other_id != ep.id and other_id not in archived_now
                        and sims[j] >= config.forget_redundancy_sim):
                    redundant = True
                    break

        if redundant and episodic_store.archive(ep.id):
            result.archived_ids.append(ep.id)
            archived_now.add(ep.id)
        else:
            result.protected += 1
    return result
