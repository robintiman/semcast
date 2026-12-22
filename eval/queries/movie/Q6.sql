-- A semantic join: the model judges every pair of the movie's reviews.
-- Pairs are unordered and review ids repeat in the data: return each pair once.
-- Needs --max-join-pairs above the movie's distinct text pairs (128 x 128).
WITH ant AS (
  SELECT id, "reviewId", "reviewText" FROM reviews
  WHERE id = 'ant_man_and_the_wasp_quantumania'
)
SELECT DISTINCT r1.id, r1."reviewId" AS "reviewId1", r2."reviewId" AS "reviewId2"
FROM ant AS r1
JOIN ant AS r2
  ON r1.id = r2.id AND r1."reviewId" < r2."reviewId"
  AND r1."reviewText" MEANS r2."reviewText" FOR 'A and B express opposite sentiments about the movie: one positive and the other negative'
LIMIT 10;
