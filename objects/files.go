package objects

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/breskos/gopher-deep/data"
)

// ReadCOCO reads a data set in the COCO format: a JSON file with the boxes and a
// folder with the images. labels holds the names of the classes. Images are read
// when they are needed and scaled to size, which must not crop them.
func ReadCOCO(file, folder string, size data.ImageSize) (set *Set, labels []string, err error) {
	raw, err := os.ReadFile(file)
	if err != nil {
		return nil, nil, err
	}
	var c struct {
		Images []struct {
			ID            int64
			File          string `json:"file_name"`
			Width, Height float64
		}
		Categories []struct {
			ID   int64
			Name string
		}
		Annotations []struct {
			Image    int64     `json:"image_id"`
			Category int64     `json:"category_id"`
			Box      []float64 `json:"bbox"`
			Crowd    int       `json:"iscrowd"`
		}
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, nil, fmt.Errorf("objects: %s: %w", file, err)
	}
	classes, images := map[int64]int{}, map[int64]int{}
	for _, k := range c.Categories {
		classes[k.ID] = len(labels)
		labels = append(labels, k.Name)
	}
	files := make([]string, len(c.Images))
	for i, m := range c.Images {
		if !filepath.IsLocal(m.File) || !(m.Width > 0) || !(m.Height > 0) {
			return nil, nil, fmt.Errorf("objects: %s: invalid image %+v", file, m)
		}
		files[i], images[m.ID] = filepath.Join(folder, m.File), i
	}
	boxes := make([][]Box, len(files))
	for _, a := range c.Annotations {
		i, ok := images[a.Image]
		class, known := classes[a.Category]
		if !ok || !known || len(a.Box) != 4 {
			return nil, nil, fmt.Errorf("objects: %s: invalid box %+v", file, a)
		}
		if a.Crowd != 0 {
			continue // one box around many things
		}
		w, h := c.Images[i].Width, c.Images[i].Height
		if b := (Box{a.Box[0] / w, a.Box[1] / h, a.Box[2] / w, a.Box[3] / h, class}).cut(); b.Width > 0 && b.Height > 0 {
			boxes[i] = append(boxes[i], b)
		}
	}
	set, err = fromFiles(files, boxes, len(labels), size)
	return set, labels, err
}

// ReadYOLO reads a data set in the YOLO format: a folder with images and one with
// text files of the same names. Every line of them is a box: the number of the
// class, the center and the size, as shares of the image. Images without a text
// file count as images without things.
func ReadYOLO(images, texts string, classes int, size data.ImageSize) (*Set, error) {
	entries, err := os.ReadDir(images)
	if err != nil {
		return nil, err
	}
	var files []string
	var boxes [][]Box
	for _, e := range entries {
		ext := filepath.Ext(e.Name())
		if !slices.Contains([]string{".png", ".jpg", ".jpeg", ".gif"}, strings.ToLower(ext)) {
			continue
		}
		name := filepath.Join(texts, strings.TrimSuffix(e.Name(), ext)+".txt")
		raw, err := os.ReadFile(name)
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return nil, err
		}
		var list []Box
		for n, line := range strings.Split(string(raw), "\n") {
			fields := strings.Fields(line)
			if len(fields) == 0 {
				continue
			}
			v := make([]float64, 5)
			for k := range v {
				if len(fields) != 5 {
					err = errors.New("need five numbers")
				} else if v[k], err = strconv.ParseFloat(fields[k], 64); err == nil {
					continue
				}
				return nil, fmt.Errorf("objects: %s: line %d: %w", name, n+1, err)
			}
			list = append(list, Box{v[1] - v[3]/2, v[2] - v[4]/2, v[3], v[4], int(v[0])}.cut())
		}
		files, boxes = append(files, filepath.Join(images, e.Name())), append(boxes, list)
	}
	return fromFiles(files, boxes, classes, size)
}

func fromFiles(files []string, boxes [][]Box, classes int, size data.ImageSize) (*Set, error) {
	if size.Crop {
		return nil, errors.New("objects: the boxes do not fit cropped images, leave Crop out")
	}
	images, err := data.ImageFiles(files, size)
	if err != nil {
		return nil, err
	}
	return NewSet(images, boxes, classes)
}
