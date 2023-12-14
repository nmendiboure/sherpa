# import random
# from classes.filament import Filament
#
# """"
# #####################################################################
# #######            KOFF1 / FRAGMENT DISRUPTION                #######
# #####################################################################
# """
#
#
# def compute_koff1(koff: float, x: int) -> float:
#     """
#     Calculate a weighted koff1 value based on the number of homologies.
#
#     Parameters
#     ----------
#     koff : float
#         koff1 value.
#     x : int
#         Size of the current fragment.
#
#     Returns
#     -------
#     float
#         Weighted koff1 value according to the number of homologies.
#
#     Notes
#     ______
#         Higher is the size and the number of homologies that composes the fragment
#         Lower will be the koff1 probability
#         According to Qi et al. Cell 2015
#     """
#
#     if x < 8:
#         return 1
#     elif x == 8:
#         return koff
#     elif x == 9:
#         return koff / 2
#     elif x <= 12:
#         return koff / 4
#     elif x <= 15:
#         return koff / 8
#     elif x <= 18:
#         return koff / 16
#     elif x <= 21:
#         return koff / 32
#     elif x <= 24:
#         return koff / 64
#     else:
#         return koff / 128
#
#
# def compute_koff2(koff: float, x: int) -> float:
#     """
#     Calculate a weighted koff1 value based on the size of the dloop.
#
#     Parameters
#     ----------
#     koff : float
#         koff1 value.
#     x : int
#         Size of the current fragment.
#
#     Returns
#     -------
#     float
#         Weighted koff1 value according to the number of homologies.
#
#     Notes
#     ______
#         Higher is the size and the number of homologies that composes the fragment
#         Lower will be the koff1 probability
#         According to Qi et al. Cell 2015
#     """
#
#     if 9 <= x < 24:
#         return koff
#     elif 25 <= x < 48:
#         return koff / 2
#     elif 49 <= x < 96:
#         return koff / 4
#     elif 97 <= x < 152:
#         return koff / 8
#     elif 153 <= x < 256:
#         return koff / 16
#     elif 257 <= x < 352:
#         return koff / 32
#     else:
#         return koff / 100
#
#
# def fragment_disruption(filament: Filament, koff1: float):
#     """
#     Remove fragments and micro-homologies from a RAD51 object that have been
#     disrupted based on the koff1 probability.
#
#     Parameters
#     ----------
#     filament : Filament Object
#         A filament object containing current filament identity, length,
#         sequence, and micro-homologies.
#     koff1 : float
#         Basal dissociation probability for micro-homology and fragment.
#     """
#
#     if not filament.fragments:
#         return
#     elif len(filament.fragments) == 1:
#         fragment = list(filament.fragments.values())[0]
#     else:
#         index = int(random.random() * len(filament.fragments))
#         fragment = list(filament.fragments.values())[index]
#
#     nb_homologies = fragment.size - len(fragment.mismatches_positions)
#     weighted_koff1 = compute_koff1(koff=koff1, x=nb_homologies)
#
#     # Draw at random a float between [0, 1[ with uniform low
#     if random.random() < weighted_koff1:
#         filament.records.koff1_disruptions_count += 1
#         filament.records.koff1_disruptions_cum_size += fragment.size
#         filament.fragments.pop(fragment.uid)
#
#
# """"
# #####################################################################
# #######               KOFF2 / DLOOP DISRUPTION                #######
# #####################################################################
# """
#
#
# def dloop_disruption(filament: Filament, koff2: int | float):
#     """
#     Disrupt dloops in RAD51 and RAD54 objects based on the koff2 probability.
#
#     Parameters
#     ----------
#     filament : Filament Object
#         A filament object containing current filament identity, length,
#         sequence, and micro-homologies.
#     koff2 : int | float
#         Basal dissociation probability for dloops.
#     """
#
#     if not filament.dloops:
#         return
#     elif len(filament.dloops) == 1:
#         dloop = list(filament.dloops.values())[0]
#     else:
#         index = int(random.random() * len(filament.dloops))
#         dloop = list(filament.dloops.values())[index]
#
#     weighted_koff2 = compute_koff2(koff2, dloop.size)
#     #   Draw at random a float between [0, 1[ with uniform low
#     if random.random() < weighted_koff2:
#         filament.records.koff2_disruptions_count += 1
#         filament.records.koff2_disruptions_cum_size += filament.dloops[dloop.uid].size
#         filament.dloops.pop(dloop.uid)
