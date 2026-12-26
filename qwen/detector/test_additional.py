import json
import tempfile
import unittest
from pathlib import Path
from train import additional_records


class AdditionalTest(unittest.TestCase):
    def test_real_annotations_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            original = [({"kit": 20086, "file_name":"k20086_v0.jpg"}, [])]
            image = {"id":1, "file_name":"session_A_004.jpg", "width":100, "height":200}
            ann = {"image_id":1, "category_id":7, "bbox":[10,20,40,80]}

            def read():
                (folder/"train.json").write_text(json.dumps({
                    "images":[image], "categories":[{"id":7,"name":"snare_drum"}],
                    "annotations":[ann]}))
                return additional_records([folder], original)

            self.assertEqual(read()[0][1], [(1, (.1,.1,.5,.5))])
            for change in ({"kit":20086}, {"split":"test"}, {"file_name":"k20086_v0.png"}):
                with self.subTest(change=change):
                    before = image.copy()
                    image.update(change)
                    with self.assertRaises(ValueError):
                        read()
                    image.clear()
                    image.update(before)
            ann["bbox"][2] = 101
            with self.assertRaises(ValueError):
                read()


if __name__ == "__main__":
    unittest.main()
