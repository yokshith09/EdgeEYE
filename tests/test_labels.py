from edgeeye.labels import yolo_line


def test_center_box():
    # 100x50 box centred in a 1000x500 image.
    assert yolo_line(2, 450, 225, 550, 275, 1000, 500) == "2 0.500000 0.500000 0.100000 0.100000"


def test_box_is_clipped_to_image():
    # Box sticks out on the left: x0=-50 is clipped to 0, so width becomes 50 px.
    assert yolo_line(0, -50, 0, 50, 100, 1000, 500) == "0 0.025000 0.100000 0.050000 0.200000"


def test_tiny_box_dropped():
    assert yolo_line(0, 10, 10, 11, 50, 1000, 500) is None
