import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from pysofaconventions import SOFAFile
import numpy as np
import torch.nn.functional as F


class HUTUBSDataset(Dataset):
    def __init__(self, hrtf_directory, anthro_csv_path, val_sub_idx, pad_size=10):
        self.hrtf_directory = hrtf_directory
        self.anthro_csv_path = anthro_csv_path
        self.val_sub_idx = val_sub_idx
        self.pad_size = pad_size
        self.load_data()

    def pad_audio(self, audio):
        return F.pad(audio.unsqueeze(0), (self.pad_size, self.pad_size), mode='reflect').squeeze(0)

    def load_data(self):
        subject = []
        hrtf_points = []
        hrtf_lo = []
        for n in range(1, 97):
            file_path = os.path.join(self.hrtf_directory, f'pp{n}_HRIRs_measured.sofa')

            sofa = SOFAFile(file_path, 'r')
            sourcePositions = sofa.getVariableValue('SourcePosition')
            subject.append(sofa)
        m = 0
        mn = 0
        for n, sofa_file in enumerate(subject):
            if n not in {17, 78, 91, self.val_sub_idx}:
                m += 1
                hrtf_data = sofa_file.getDataIR()
                for point in range(440):
                    p = sourcePositions[point]
                    azimuth = p[0]
                    elevation = p[1]
                    if elevation == 0:
                        hrtf_point = hrtf_data[point, 0, :]
                        hrtf_point = self.pad_audio(torch.from_numpy(hrtf_point.data))
                        if np.isnan(hrtf_point.any()):
                            print(f"nan detected at subject: {n} point: {point}")
                        hrtf_points.append({'hrtf': hrtf_point, 'point': point, 'azimuth': azimuth, 'elevation': elevation, 'subj': n, 'subj_2': m})

            if n == self.val_sub_idx:
                 mn += 1
                 hrtf_data = sofa_file.getDataIR()
                 for point in range(440):
                    p = sourcePositions[point]
                    azimuth = p[0]
                    elevation = p[1]
                    if elevation == 0:
                        print(f'position: {point}, direction: {p}')
                        hrtf_point = hrtf_data[point, 0, :]
                        hrtf_point = self.pad_audio(torch.from_numpy(hrtf_point.data))
                        if np.isnan(hrtf_point.any()):
                            print(f"nan detected at subject: {n} point: {point}")
                        hrtf_lo.append({'hrtf': hrtf_point, 'point': point, 'azimuth': azimuth, 'elevation': elevation, 'subj': n, 'subj_2': mn})


        train_hrtf_data = torch.stack([item['hrtf'] for item in hrtf_points])
        global_mean = torch.mean(train_hrtf_data)
        global_std = torch.std(train_hrtf_data)

        af_csv = pd.read_csv(self.anthro_csv_path, header=0)
        head_lo = torch.tensor(af_csv.iloc[self.val_sub_idx, 1:14].values)
        ears_lo = torch.tensor(af_csv.iloc[self.val_sub_idx, 14:26].values)
        subs_to_delete = torch.tensor([17, 78, 91, self.val_sub_idx])
        head_measurements = torch.from_numpy(np.delete(af_csv.iloc[:, 1:14].values, subs_to_delete, axis=0))
        ear_measurements = torch.from_numpy(np.delete(af_csv.iloc[:, 14:26].values, subs_to_delete, axis=0))
        anthro_measurements = torch.cat((head_measurements, ear_measurements), dim=1)
        anthro_mean = torch.mean(anthro_measurements)
        anthro_std = torch.std(anthro_measurements)

        self.normalized_dataset = [
            {
                'hrtf': (item['hrtf'] - global_mean) / global_std,
                'point': item['point'],
                'subject_id': item['subj'] + 1,
                'azimuth': item['azimuth'],
                'elevation': item['elevation'],
                'head_measurements': torch.reciprocal(1 + torch.exp((head_measurements[item['subj_2'] - 1] - anthro_mean)/ anthro_std)),
                'ear_measurements': torch.reciprocal(1 + torch.exp((ear_measurements[item['subj_2'] - 1] - anthro_mean)/ anthro_std)),
                'global_std': global_std,
                'global_mean': global_mean
            }

            for item in hrtf_points
        ]

        self.leave_out_subject = [

            {
            'hrtf': (item['hrtf'] - global_mean) / global_std,
            'point': item['point'],
            'subject_id': item['subj'] + 1,
            'azimuth': item['azimuth'],
            'elevation': item['elevation'],
            'head_measurements': torch.reciprocal(
                1 + torch.exp((head_lo - anthro_mean) / anthro_std)),
            'ear_measurements': torch.reciprocal(
                1 + torch.exp((ears_lo - anthro_mean) / anthro_std)),
            'global_std': global_std,
            'global_mean': global_mean
            }
            for item in hrtf_lo
        ]

    def __len__(self):
        return len(self.normalized_dataset), len(self.leave_out_subject)

    def __getitem__(self, idx):
        if idx == 0:
            return self.normalized_dataset

        elif idx == 1:
            return self.leave_out_subject


def collate_fn(batch):

    audio_batch = [item['hrtf'] for item in batch]
    subject_id_batch = [item['subject_id'] for item in batch]
    point_batch = [item['point'] for item in batch]
    head_measurements_batch = [item['head_measurements']for item in batch]
    ear_measurements_batch = [item['ear_measurements'] for item in batch]

    return {'hrtf': torch.stack(audio_batch),
            'point': torch.tensor(point_batch),
            'subject_id': torch.LongTensor(subject_id_batch),
            'head_measurements': torch.stack(head_measurements_batch),
            'ear_measurements': torch.stack(ear_measurements_batch),
            }
