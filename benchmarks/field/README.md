# IPIN 보행 특징과 기준점

지하길 프로젝트에서 아래 원자료를 가공했다. 출발 지점과 시각을 원점으로 바꾸고 2 Hz 관성 특징, 상대 위치 관측과 리듬 특징을 계산했다. 각 기록에서 첫 기준점을 제외한 상대 기준점을 별도 파일에 보관했다. 훈련·검증용 기준 시각은 기존 평가 기록의 반초 단위 틱에 맞췄다. 시험은 원래의 경과 시각을 보존했다. 원본의 사진, 절대 좌표, 이름, 무선 식별자는 포함하지 않는다.

아래 IPIN 자료 및 가공한 NPZ 데이터에 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)을 적용한다. 재사용 시 원저자와 출처, 라이선스, 변경 내역을 유지한다. 아래 저자들이 지하길의 실험이나 결과를 보증하는 것은 아니다.

- IPIN 2016 · [Datasets and Supporting Materials for the IPIN 2016 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.2791530) · Ruiz, Antonio Ramón Jimenez / Mendoza-Silva, Germán Martín / Montoliu, Raul / Seco, Fernando / Torres-Sospedra, Joaquín
- IPIN 2017 · [Datasets and Supporting Materials for the IPIN 2017 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.2823924) · Ruiz, Antonio Ramon Jimenez / Mendoza-Silva, Germán Martín / Seco, Fernando / Torres-Sospedra, Joaquín
- IPIN 2018 · [Datasets and Supporting Materials for the IPIN 2018 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.2823964) · Ruiz, Antonio Ramón Jiménez / Mendoza-Silva, Germán Martín / Ortiz, Miguel / Perez-Navarro, Antoni / Perul, Johan / Seco, Fernando / Torres-Sospedra, Joaquín
- IPIN 2019 · [Datasets and Supporting Materials for the IPIN 2019 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.3606765) · Antonio Ramón Jiménez Ruiz / Antoni Perez-Navarro / Antonino Crivello / Germán Martín Mendoza-Silva / Fernando Seco / Miguel Ortiz / Johan Perul / Joaquín Torres-Sospedra
- IPIN 2021 · [Datasets and Supporting Materials for the IPIN 2021 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.5948678) · Torres-Sospedra, Joaquin / Polo, Fernando Aranda / Parralejo, Felipe / Parent, Vladimir Bellavista / Alvarez, Fernando / Pérez-Navarro, Antoni / Jimenez, Antonio R. / Seco, Fernando
- IPIN 2022 · [Datasets and Supporting Materials for the IPIN 2022 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.7612915) · Torres-Sospedra, Joaquín / Silva, Ivo / Pendao, Cristiano / Moreira, Adriano / Meneses, Filipe / Costa, Antonio / Nicolau, Maria João / Gonzalez-Perez, Alberto / Jiménez, Antonio Ramón / Pérez-Navarro, Antoni
- IPIN 2024 · [Datasets and Supporting Materials for the IPIN 2024 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.13931119) · Torres Sospedra, Joaquin / Crivello, Antonino / Stahlke, Maximilian / Potortì, Francesco / Ortiz, Miguel / Li, Ziyou / Perez-Navarro, Antoni / Jimenez Ruiz, Antonio Ramon
- IPIN 2025 · [Datasets and Supporting Materials for the IPIN 2025 Competition Track 3 (Smartphone-based, off-site)](https://doi.org/10.5281/zenodo.17087349) · Torres-Sospedra, Joaquín / Jimenez Ruiz, Antonio Ramon / Perez-Navarro, Antoni / Palumbo, Filippo / La Rosa, Davide / Potortì, Francesco / Klus, Lucie / Klus, Roman / Ometov, Aleksandr / Lohan, Elena Simona / Nurmi, Jari / Ortiz, Miguel

활동 특징 계산에는 Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L. & Parra, X. (2013)의 [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K)으로 학습한 보조 분류기를 사용했다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

고정 속력 보정 계수를 학습할 때 [Indoor Location & Navigation](https://www.kaggle.com/competitions/indoor-location-navigation) 훈련 기록 384건도 사용했다. [센서 표](https://www.kaggle.com/datasets/aatiffraz/indoor-location-navigation-tabular-data) 및 [기준점](https://www.kaggle.com/datasets/robikscube/indoor-location-train-waypoints)은 이 저장소에서 재배포하지 않는다. 학습된 계수만 `real/weights/speed.npz`에 포함한다.

[파일 규격과 재현 방법](../../docs/FIELD_REPRO.md)
