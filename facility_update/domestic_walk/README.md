# 국내 역 실측 자료 추가 확인

2026년 12월 28일. 새로 확인한 자료 중 **국내 역의 사전 지도와 연속 보행 센서, 독립 측정한 위치·층·통과 시각이 한 세션으로 연결된 공개 시험은 0건**이다. 왕십리역과 동대문역사문화공원역에서도 [기존 조사](../consensus/SOURCES.md)에 추가할 공개 보행 세션을 찾지 못했다. 공개 설명·파일 목록·전처리 코드만 확인했다. 신청, 약정 동의, 원본 기록·정답 열람은 하지 않았다.

## 1호선 수원역

[고려대 성진원의 2024년 석사논문](https://dcollection.korea.ac.kr/srch/srchDetail/000000278675)은 2층 대합실과 1층 승강장에서 CAD 도면·답사로 수집한 시설 정보와 자기장 위치 추정을 결합했다. [2020년 수원역 환승 실험](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002678354)은 본 실험 28명의 보행·시선 관찰 연구다. 양쪽 모두 공개 서지에 동일 보행의 센서 파일과 측량 기준점 시각을 내려받는 링크가 없다. 교육기관과 자료 협력이 가능해질 경우 **수원역 CAD와 자기장 맵을 연결한 기준점 및 같은 시연의 센서·시각 기록**의 보존 여부를 먼저 확인한다. 논문의 47%는 길찾기 시간 개선 수치다.

## 강남역

- [네이버랩스의 실제 배포 목록](https://www.naverlabs.com/blogDetail?seq=33899)에 지하 1층 1.3 GB, 지하 2층 177 MB의 지도 제작용 LiDAR 묶음이 따로 있다. [연구진의 수집 방식](https://europe.naverlabs.com/blog/first-of-a-kind-large-scale-localization-datasets-in-crowded-indoor-spaces/)에 따르면 기준 궤적은 M1X 측량 장비의 자세다. 휴대전화 보행과 독립적인 층 통과 시각은 확인되지 않았다. 배포처는 BY-NC-ND 및 연구 목적 파생물 조건을 안내한다. 앱 재배포 허용 여부는 별도 확인이 필요하다.
- [강남역 3차원 지적·BIM 연구 2015년](https://www.mdpi.com/1424-8220/15/12/29833)은 출입구 기준점 6개와 지하 1층 126곳·2층 45곳의 고정식 레이저 측량을 사용했다. 직접 측량은 주로 통행 구역에 한정됐다. 이 기준점을 네이버랩스나 현재 앱에도 그대로 적용할 근거는 없다.

## 별도 국내 보행 후보

[KAIST DeepILS 연구진](https://github.com/OmerTariq-KAIST/DeepILS-IoT-Journal-2025#dataset)의 [통합 배포 링크](https://drive.google.com/file/d/1qtACj3BOiiOi0pgD0BrE8zD5OmH-Xi1A/view?usp=sharing)는 확인 시 HTTP 404였다. 별도 [공개 저장소 파일 목록](https://github.com/OmerTariq-KAIST/DeepILS-IoT-Journal-2025/tree/4fd65aa9564075810dab494d43610857dc3e1d01/dataset)에는 교내 KIOD 8개, 인천공항 INAIOD 2개의 `data.csv` 항목이 있다. 파일 수를 독립 보행 수로 집계하지 않았다.

[KIOD 전처리](https://github.com/OmerTariq-KAIST/DeepILS-IoT-Journal-2025/blob/master/dataset/KIOD/read_data_s10.py#L162-L263)와 [INAIOD 전처리](https://github.com/OmerTariq-KAIST/DeepILS-IoT-Journal-2025/blob/master/dataset/INAIOD/preprocess_deepils.py#L156-L257)는 카메라 자세 시각에 맞춰 가속도·각속도 등을 보간한다. 같은 출력에 정답 위치와 자세가 포함되어 입력에서 분리해야 한다. 기압·층·시설 통과 열과 역 사전 지도는 확인되지 않았다. 이용 허락과 원래 센서 수신 시각을 확인할 때까지 관성 이동량 보조 후보로만 보류한다. 공항철도 승강장의 보행으로 해석하지 않는다.

[고려대 지하 하나스퀘어 연구 2025년](https://www.mdpi.com/1424-8220/25/23/7291)은 자기장 지도로 생성한 40만 경로와 6개 실시간 시험 경로를 구분한다. 별도 원본 파일은 자료 제공 문구에서 확인되지 않았다.
