ARG BASE_IMAGE=kalibr:ros1_20_04_base
FROM ${BASE_IMAGE}

ENV KALIBR_MANUAL_FOCAL_LENGTH_INIT=1
WORKDIR /data

ENTRYPOINT ["/bin/bash", "-lc"]
CMD ["source /catkin_ws/devel/setup.bash && cd /data && exec bash"]
