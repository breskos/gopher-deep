package synth

import (
	"math"
	"strings"

	"github.com/breskos/gopher-deep/tensor"
)

// Demand returns an hourly series that resembles the electricity demand of a
// town, [hours, 4]: the demand, the sine and cosine of the time of day, and 1
// at weekends. The demand has a daily and a weekly rhythm, a slowly changing
// influence like the weather and noise of deviation 0.05.
func Demand(hours int, seed uint64) (*tensor.Tensor, error) {
	x, err := tensor.New(hours, 4)
	if err != nil {
		return nil, err
	}
	rng := Rand(seed)
	weather := 0.0
	for h := range hours {
		day, weekend := 2*math.Pi*float64(h%24)/24, 0.0
		if h/24%7 >= 5 {
			weekend = 1
		}
		weather = 0.98*weather + 0.06*rng.NormFloat64()
		demand := (1-0.5*weekend)*(math.Sin(day-2)+0.5*math.Sin(2*day)) - 0.4*weekend + weather + 0.05*rng.NormFloat64()
		copy(x.Data()[4*h:], []float32{float32(demand), float32(math.Sin(day)), float32(math.Cos(day)), float32(weekend)})
	}
	return x, nil
}

// Reviews returns n short restaurant reviews and their class: 0 for negative,
// 1 for positive. A "not" turns the meaning of the next word around, and after
// "but" follows the part that counts, so the order of the words matters.
func Reviews(n int, seed uint64) (texts []string, classes []int) {
	rng := Rand(seed)
	pick := func(words string) string {
		w := strings.Fields(words)
		return w[rng.IntN(len(w))]
	}
	part := func(class int) string {
		s := "the " + pick("pizza soup service coffee staff music room dessert waiter bread") + " was " + pick("really very quite , ,")
		s = strings.ReplaceAll(s, " ,", "")
		word := class
		if rng.IntN(2) == 0 {
			s, word = s+" not", 1-class
		}
		if word == 1 {
			return s + " " + pick("good great friendly lovely excellent nice")
		}
		return s + " " + pick("bad awful terrible boring horrible poor")
	}
	for range n {
		class := rng.IntN(2)
		var text string
		switch rng.IntN(3) {
		case 0:
			text = part(class)
		case 1:
			text = part(class) + " and " + part(class)
		default:
			text = part(1-class) + " but " + part(class)
		}
		texts, classes = append(texts, text+"."), append(classes, class)
	}
	return texts, classes
}
